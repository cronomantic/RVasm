"""
Output format generators for RVasm.

Supports:
  - Raw binary
  - MEM hex  (Verilog $readmemh compatible)
  - MEM binary (Verilog $readmemb compatible)
  - Intel HEX
"""

import struct
import os
import tempfile


# ---------------------------------------------------------------------------
# Safe file writing (atomic writes with error protection)
# ---------------------------------------------------------------------------

def _write_file_safely(path, data, is_binary=True):
    """
    Write data to a file safely using atomic operations.
    
    First writes to a temporary file in the same directory, then atomically
    renames it to the target path. If any error occurs, the temporary file
    is cleaned up and the original file remains untouched.
    
    :param path: target file path
    :param data: bytes or string to write
    :param is_binary: True for binary mode, False for text mode
    :raises: any exceptions from file operations
    """
    # Create temporary file in the same directory to ensure same filesystem
    # (important for atomic rename on all platforms)
    target_dir = os.path.dirname(path) or '.'
    
    try:
        # Create temp file descriptor
        fd, tmp_path = tempfile.mkstemp(dir=target_dir, prefix='.tmp_', suffix='.out')
        try:
            # Write data to temp file
            if is_binary:
                with os.fdopen(fd, 'wb') as f:
                    f.write(data)
            else:
                with os.fdopen(fd, 'w') as f:
                    f.write(data)
            
            # On success, atomically rename temp -> target
            # On Windows, need to remove target first if it exists
            if os.path.exists(path):
                os.remove(path)
            os.rename(tmp_path, path)
        except Exception:
            # Clean up temp file on any error
            if os.path.exists(tmp_path):
                try:
                    os.close(fd)
                except (OSError, ValueError):
                    pass
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
    except Exception as e:
        # Re-raise with more context
        raise OSError(f'Failed to write {path}: {e}') from e


# ---------------------------------------------------------------------------
# Raw binary
# ---------------------------------------------------------------------------

def write_binary(sections, path, base_address=0):
    """
    Write a flat binary image.

    Gaps between sections are filled with zero bytes.

    :param sections: list of (address, bytes) sorted by address
    :param path:     output file path
    :param base_address: starting address of the image
    """
    if not sections:
        _write_file_safely(path, b'', is_binary=True)
        return

    start = min(addr for addr, _ in sections)
    if start < base_address:
        raise ValueError(
            f'Section at 0x{start:08X} is below base address 0x{base_address:08X}'
        )

    # Find span
    end = max(addr + len(data) for addr, data in sections)
    size = end - base_address
    buf = bytearray(size)

    for addr, data in sections:
        off = addr - base_address
        if off < 0:
            raise ValueError(
                f'Section at 0x{addr:08X} is below base address 0x{base_address:08X}'
            )
        buf[off:off + len(data)] = data

    _write_file_safely(path, bytes(buf), is_binary=True)


# ---------------------------------------------------------------------------
# MEM hex (Verilog $readmemh)
# ---------------------------------------------------------------------------

def write_memh(sections, path, base_address=0, words=True):
    """
    Write a Verilog-compatible MEM hex file (for use with $readmemh).

    By default each line is one 32-bit word in hex.
    If words=False, each line is one byte in hex.

    Address tags (@addr) are emitted whenever the address is non-contiguous.

    :param sections: list of (address, bytes) sorted by address
    :param path:     output file path
    :param base_address: base address subtracted from all addresses
    :param words:    True = 32-bit words, False = bytes
    """
    lines = []
    last_addr = None

    for addr, data in sorted(sections, key=lambda x: x[0]):
        # Pad data to word boundary if needed
        if words:
            # pad to 4-byte alignment
            if len(data) % 4:
                data = data + b'\x00' * (4 - len(data) % 4)

        unit = 4 if words else 1
        n_units = len(data) // unit

        for i in range(n_units):
            unit_addr = (addr - base_address) // unit + i
            if last_addr is None or unit_addr != last_addr:
                lines.append(f'@{unit_addr:08X}')
            if words:
                word = struct.unpack_from('<I', data, i * 4)[0]
                lines.append(f'{word:08X}')
            else:
                lines.append(f'{data[i]:02X}')
            last_addr = unit_addr + 1

    content = '\n'.join(lines)
    if lines:
        content += '\n'
    _write_file_safely(path, content, is_binary=False)


# ---------------------------------------------------------------------------
# MEM binary (Verilog $readmemb)
# ---------------------------------------------------------------------------

def write_memb(sections, path, base_address=0, words=True):
    """
    Write a Verilog-compatible MEM binary file (for use with $readmemb).

    Each line is a 32-bit word in binary (ones and zeros) or one byte.
    Address tags are emitted as needed.

    :param sections: list of (address, bytes)
    :param path:     output file path
    :param base_address: base address
    :param words:    True = 32-bit words, False = bytes
    """
    lines = []
    last_addr = None

    for addr, data in sorted(sections, key=lambda x: x[0]):
        if words:
            if len(data) % 4:
                data = data + b'\x00' * (4 - len(data) % 4)

        unit = 4 if words else 1
        n_units = len(data) // unit

        for i in range(n_units):
            unit_addr = (addr - base_address) // unit + i
            if last_addr is None or unit_addr != last_addr:
                lines.append(f'@{unit_addr:08X}')
            if words:
                word = struct.unpack_from('<I', data, i * 4)[0]
                lines.append(f'{word:032b}')
            else:
                lines.append(f'{data[i]:08b}')
            last_addr = unit_addr + 1

    content = '\n'.join(lines)
    if lines:
        content += '\n'
    _write_file_safely(path, content, is_binary=False)


# ---------------------------------------------------------------------------
# Intel HEX
# ---------------------------------------------------------------------------

def _ihex_record(rec_type, address, data):
    """Build a single Intel HEX record string (without newline)."""
    byte_count = len(data)
    checksum = (byte_count + (address >> 8) + (address & 0xFF) + rec_type
                + sum(data)) & 0xFF
    checksum = ((~checksum) + 1) & 0xFF
    body = bytes([byte_count, (address >> 8) & 0xFF, address & 0xFF, rec_type]) + bytes(data)
    return ':' + body.hex().upper() + f'{checksum:02X}'


def write_ihex(sections, path, base_address=0):
    """
    Write an Intel HEX file.

    Handles 32-bit addresses via Extended Linear Address records.

    :param sections: list of (address, bytes)
    :param path:     output file path
    :param base_address: offset applied to all addresses
    """
    lines = []
    current_upper = None

    for addr, data in sorted(sections, key=lambda x: x[0]):
        pos = 0
        while pos < len(data):
            abs_addr = addr + pos
            upper = (abs_addr >> 16) & 0xFFFF
            if upper != current_upper:
                # Emit Extended Linear Address record
                ula_data = [(upper >> 8) & 0xFF, upper & 0xFF]
                lines.append(_ihex_record(4, 0, ula_data))
                current_upper = upper
            chunk_size = min(16, len(data) - pos)
            chunk = data[pos:pos + chunk_size]
            lower_addr = abs_addr & 0xFFFF
            lines.append(_ihex_record(0, lower_addr, chunk))
            pos += chunk_size

    # EOF record
    lines.append(_ihex_record(1, 0, []))

    content = '\n'.join(lines) + '\n'
    _write_file_safely(path, content, is_binary=False)
