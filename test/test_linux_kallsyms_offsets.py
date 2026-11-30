"""Tests for Linux kallsyms symbol address resolution across kernel layouts,
including kernels >= 7.0 where kallsyms_relative_base was removed (a081b5789255)."""

import struct
from typing import Dict, List, Optional, Tuple

from volatility3.framework import contexts, interfaces
from volatility3.framework.configuration import requirements
from volatility3.framework.symbols.linux import kallsyms


class SparseVirtualLayer(interfaces.layers.DataLayerInterface):
    """Minimal sparse virtual memory layer for testing Kallsyms at realistic kernel addresses."""

    def __init__(
        self,
        context: interfaces.context.ContextInterface,
        name: str,
        bits_per_register: int,
        address_mask: int,
        regions: Dict[int, bytes],
    ) -> None:
        super().__init__(context=context, config_path=name, name=name)
        self.bits_per_register = bits_per_register
        self._entry_format = "<Q" if bits_per_register == 64 else "<I"
        self._address_mask = address_mask
        self._regions = regions

    @property
    def address_mask(self) -> int:
        return self._address_mask

    @property
    def maximum_address(self) -> int:
        return self._address_mask

    @property
    def minimum_address(self) -> int:
        return 0

    def is_valid(self, offset: int, length: int = 1) -> bool:
        try:
            self.read(offset, length)
            return True
        except interfaces.layers.exceptions.InvalidAddressException:
            return False

    def read(self, offset: int, length: int, pad: bool = False) -> bytes:
        offset &= self._address_mask
        for base, data in self._regions.items():
            if base <= offset and offset + length <= base + len(data):
                start = offset - base
                return data[start : start + length]
        raise interfaces.layers.exceptions.InvalidAddressException(
            self.name, offset, f"Unmapped test address 0x{offset:x}"
        )

    def write(self, offset: int, data: bytes) -> None:
        raise NotImplementedError


def _build_kallsyms_fixture(
    symbols: List[Tuple[str, str, int]],
    rodata_base: int,
    bits_per_register: int,
    address_mask: int,
    mode: str,
    relative_base: Optional[int] = None,
) -> Tuple[contexts.Context, kallsyms.KASConfig]:
    """Construct a minimal in-memory kallsyms layout for the given symbol table.

    mode:
        - "pcrel": Linux >= 7.0 64-bit / relocatable 32-bit (signed PC32 offsets, no relative_base)
        - "u32_abs": Linux >= 7.0 non-relocatable 32-bit (raw u32 addresses, no relative_base)
        - "relative_base": Linux 4.6 - 6.x (kallsyms_relative_base present)
    """
    # Identity token table: token i is chr(i) + "\x00" (2 bytes per token)
    token_table = b"".join(bytes([i, 0]) for i in range(256))
    token_index = b"".join(struct.pack("<H", i * 2) for i in range(256))

    names_bytes = bytearray()
    markers = [0]
    for idx, (sym_type, sym_name, _addr) in enumerate(symbols):
        if idx and idx % 256 == 0:
            markers.append(len(names_bytes))
        raw = (sym_type + sym_name).encode("ascii")
        assert len(raw) < 0x80
        names_bytes.append(len(raw))
        names_bytes.extend(raw)

    num_syms_addr = rodata_base
    offsets_addr = rodata_base + 0x100
    names_addr = rodata_base + 0x200
    markers_addr = rodata_base + 0x400
    token_table_addr = rodata_base + 0x500
    token_index_addr = rodata_base + 0x800
    relbase_addr = rodata_base + 0xB00 if mode == "relative_base" else None

    offsets_bytes = bytearray()
    for idx, (_sym_type, _sym_name, addr) in enumerate(symbols):
        entry_addr = offsets_addr + idx * 4
        if mode == "pcrel":
            delta = addr - entry_addr
            offsets_bytes.extend(struct.pack("<i", delta))
        elif mode == "u32_abs":
            offsets_bytes.extend(struct.pack("<I", addr & 0xFFFFFFFF))
        elif mode == "relative_base":
            assert relative_base is not None
            # Negative entry encodes relative_base - 1 - sym_addr == addr
            encoded = relative_base - 1 - addr
            offsets_bytes.extend(struct.pack("<i", encoded))
        else:
            raise ValueError(f"Unknown mode {mode}")

    regions: Dict[int, bytes] = {
        num_syms_addr: struct.pack("<I", len(symbols)),
        offsets_addr: bytes(offsets_bytes),
        names_addr: bytes(names_bytes),
        markers_addr: b"".join(struct.pack("<I", m) for m in markers),
        token_table_addr: token_table,
        token_index_addr: token_index,
    }
    if relbase_addr is not None and relative_base is not None:
        fmt = "<Q" if bits_per_register == 64 else "<I"
        regions[relbase_addr] = struct.pack(fmt, relative_base)

    stext = symbols[0][2]
    etext = symbols[-1][2] + 0x40

    context = contexts.Context()
    layer = SparseVirtualLayer(
        context=context,
        name="primary",
        bits_per_register=bits_per_register,
        address_mask=address_mask,
        regions=regions,
    )
    context.layers.add_layer(layer)

    kas_config = kallsyms.KASConfig(
        num_syms_address=num_syms_addr,
        names_address=names_addr,
        token_table_address=token_table_addr,
        token_index_address=token_index_addr,
        offsets_address=offsets_addr,
        relative_base_address=relbase_addr,
        markers_address=markers_addr,
        _stext=stext,
        _etext=etext,
        _end=etext + 0x1000,
        num_syms_type_size=4,
        markers_type_size=4,
        kernel_symbol_size=12,
    )
    return context, kas_config


def test_kallsyms_linux7_64bit_pcrel_offsets():
    """Kernels >= 7.0 (64-bit) have no kallsyms_relative_base and resolve both
    negative (.text before kallsyms_offsets) and positive (.data after kallsyms_offsets)
    PC32 offsets relative to &kallsyms_offsets[idx]."""
    address_mask = 0xFFFFFFFFFFFF  # Intel32e 48-bit canonical mask
    rodata_base = 0xFFFF82000000
    symbols = [
        ("T", "_stext", 0xFFFF81000000),
        ("T", "do_syscall_64", 0xFFFF81204000),
        ("T", "hrtimer_nanosleep", 0xFFFF81408000),
        ("D", "late_text_sym", 0xFFFF82500000),
    ]
    context, kas_config = _build_kallsyms_fixture(
        symbols=symbols,
        rodata_base=rodata_base,
        bits_per_register=64,
        address_mask=address_mask,
        mode="pcrel",
    )

    kas = kallsyms.Kallsyms(
        context=context,
        layer_name="primary",
        module_name="kernel",
        kas_config=kas_config,
    )

    resolved = [(s.type, s.name, s.address) for s in kas.get_core_symbols()]
    assert resolved == symbols

    hit = kas.core_lookup_address(0xFFFF81204010)
    assert hit is not None
    assert hit.name == "do_syscall_64"
    assert hit.address == 0xFFFF81204000


def test_kallsyms_linux7_32bit_relocatable_pcrel_offsets():
    """Relocatable 32-bit kernels >= 7.0 also use PC32 offsets without kallsyms_relative_base."""
    address_mask = 0xFFFFFFFF
    rodata_base = 0xC1400000
    symbols = [
        ("T", "_stext", 0xC0100000),
        ("T", "schedule", 0xC0600000),
        ("D", "jiffies", 0xC1800000),
    ]
    context, kas_config = _build_kallsyms_fixture(
        symbols=symbols,
        rodata_base=rodata_base,
        bits_per_register=32,
        address_mask=address_mask,
        mode="pcrel",
    )

    kas = kallsyms.Kallsyms(
        context=context,
        layer_name="primary",
        module_name="kernel",
        kas_config=kas_config,
    )

    resolved = [(s.type, s.name, s.address) for s in kas.get_core_symbols()]
    assert resolved == symbols


def test_kallsyms_linux7_32bit_non_relocatable_u32_addresses():
    """Non-relocatable 32-bit kernels >= 7.0 embed raw u32 addresses directly in kallsyms_offsets."""
    address_mask = 0xFFFFFFFF
    rodata_base = 0xC1400000
    symbols = [
        ("T", "_stext", 0xC0100000),
        ("T", "do_IRQ", 0xC0200000),
        ("D", "init_task", 0xC1600000),
    ]
    context, kas_config = _build_kallsyms_fixture(
        symbols=symbols,
        rodata_base=rodata_base,
        bits_per_register=32,
        address_mask=address_mask,
        mode="u32_abs",
    )

    kas = kallsyms.Kallsyms(
        context=context,
        layer_name="primary",
        module_name="kernel",
        kas_config=kas_config,
    )

    resolved = [(s.type, s.name, s.address) for s in kas.get_core_symbols()]
    assert resolved == symbols


def test_kallsyms_legacy_relative_base_unchanged():
    """Kernels 4.6 - 6.x with kallsyms_relative_base continue to use relative_base - 1 - sym_addr."""
    address_mask = 0xFFFFFFFFFFFF
    rodata_base = 0xFFFF82000000
    relative_base = 0xFFFF81000000
    symbols = [
        ("T", "_stext", 0xFFFF81000000),
        ("T", "vfs_read", 0xFFFF81300000),
    ]
    context, kas_config = _build_kallsyms_fixture(
        symbols=symbols,
        rodata_base=rodata_base,
        bits_per_register=64,
        address_mask=address_mask,
        mode="relative_base",
        relative_base=relative_base,
    )

    kas = kallsyms.Kallsyms(
        context=context,
        layer_name="primary",
        module_name="kernel",
        kas_config=kas_config,
    )

    resolved = [(s.type, s.name, s.address) for s in kas.get_core_symbols()]
    assert resolved == symbols
    assert requirements.VersionRequirement.matches_required(
        (1, 0, 0), kallsyms.Kallsyms.version
    )
