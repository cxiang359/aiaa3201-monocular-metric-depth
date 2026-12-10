"""List/extract exact file members via system libarchive (never archive-selected paths)."""
import argparse
import ctypes as C
from ctypes.util import find_library
from pathlib import Path
import tempfile

lib = C.CDLL(find_library("archive"))
types = {
    "archive_read_new": (C.c_void_p, []),
    "archive_read_support_filter_all": (C.c_int, [C.c_void_p]),
    "archive_read_support_format_7zip": (C.c_int, [C.c_void_p]),
    "archive_read_open_filename": (C.c_int, [C.c_void_p, C.c_char_p, C.c_size_t]),
    "archive_read_next_header": (C.c_int, [C.c_void_p, C.POINTER(C.c_void_p)]),
    "archive_entry_pathname": (C.c_char_p, [C.c_void_p]),
    "archive_entry_size": (C.c_longlong, [C.c_void_p]),
    "archive_entry_filetype": (C.c_uint, [C.c_void_p]),
    "archive_read_data": (C.c_ssize_t, [C.c_void_p, C.c_void_p, C.c_size_t]),
    "archive_read_data_skip": (C.c_int, [C.c_void_p]),
    "archive_error_string": (C.c_char_p, [C.c_void_p]),
    "archive_read_free": (C.c_int, [C.c_void_p]),
}
for name, (ret, args) in types.items():
    f = getattr(lib, name)
    f.argtypes, f.restype = args, ret


def run(path, member=None, destination=None):
    archive = lib.archive_read_new()
    if not archive:
        raise OSError("could not allocate archive")
    def check(code):
        if code < 0:
            raise OSError(lib.archive_error_string(archive))
        return code
    try:
        check(lib.archive_read_support_filter_all(archive))
        check(lib.archive_read_support_format_7zip(archive))
        check(lib.archive_read_open_filename(archive, bytes(path), 1024*1024))
        entry, buffer = C.c_void_p(), C.create_string_buffer(1024*1024)
        while check(lib.archive_read_next_header(archive, C.byref(entry))) != 1:
            name = lib.archive_entry_pathname(entry).decode("utf-8")
            size = lib.archive_entry_size(entry)
            if lib.archive_entry_filetype(entry) == 0o100000:
                if member is None:
                    print(f"{size}\t{name}")
                elif name == member:
                    with tempfile.NamedTemporaryFile(dir=destination.parent) as tmp:
                        written = 0
                        while n := check(lib.archive_read_data(archive, buffer, len(buffer))):
                            written += n
                            if written > size:
                                raise ValueError("archive member exceeds header")
                            tmp.write(memoryview(buffer).cast("B")[:n])
                        if written != size:
                            raise ValueError("short archive member")
                        tmp.flush()
                        # A fixed destination chosen by the caller, not the archive.
                        with open(tmp.name, "rb") as f, destination.open("xb") as dst:
                            import shutil
                            shutil.copyfileobj(f, dst)
                    return
            check(lib.archive_read_data_skip(archive))
        if member is not None:
            raise FileNotFoundError(member)
    finally:
        lib.archive_read_free(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--member")
    parser.add_argument("--destination", type=Path)
    a = parser.parse_args()
    if bool(a.member) != bool(a.destination):
        parser.error("specify both member and destination")
    run(a.archive, a.member, a.destination)
