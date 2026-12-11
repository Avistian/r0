"""Validate bounded native NPY headers before allocating external arrays."""

import math
import struct
import zipfile
from pathlib import Path

import numpy as np

from r0.modules.generation.lib.official_config import TabICLv2Config


def validate_transport(path: Path, config: TabICLv2Config) -> None:
    expected = {
        "x.npy": ((config.rows, config.features), np.dtype("float32")),
        "y.npy": (
            (config.rows,),
            np.dtype("int64" if config.task == "classification" else "float32"),
        ),
    }
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) != 2
            or set(archive.namelist()) != set(expected)
            or sum(item.file_size for item in members) > config.max_transport_bytes
        ):
            raise ValueError("native array transport exceeds allowed contents/budget")
        for member in members:
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version not in ((1, 0), (2, 0)):
                    raise ValueError("unsupported native array header version")
                length_format = "<H" if version == (1, 0) else "<I"
                length_bytes = stream.read(struct.calcsize(length_format))
                if len(length_bytes) != struct.calcsize(length_format):
                    raise ValueError("truncated native array header")
                header_length = struct.unpack(length_format, length_bytes)[0]
                if header_length > 10000:
                    raise ValueError("native array header exceeds budget")
                stream.seek(8)
                reader = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, _fortran_order, dtype = reader(stream, max_header_size=10000)
                expected_shape, expected_dtype = expected[member.filename]
                if shape != expected_shape or dtype != expected_dtype or dtype.hasobject:
                    raise ValueError("native array header shape/dtype mismatch")
                if stream.tell() + math.prod(expected_shape) * dtype.itemsize != member.file_size:
                    raise ValueError("native array header and payload size disagree")
