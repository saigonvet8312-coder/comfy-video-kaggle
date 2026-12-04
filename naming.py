"""Đọc dòng prompt dạng "1. [00:00.000-00:02.120] nội dung" và mốc thời gian trong tên file."""
import re

_NUM = re.compile(r"^\s*(\d+)[\.\)]\s*")
_TIME = re.compile(r"^\s*\[\s*\d+:\d{1,2}(?:[\.:]\d+)?\s*-\s*\d+:\d{1,2}(?:[\.:]\d+)?\s*\]\s*")
# tên file dạng M1002-0_0_6-0_0_14 (giờ_phút_giây, giây làm tròn xuống)
_NAME_TIME = re.compile(r"-(\d+)_(\d+)_(\d+)-(\d+)_(\d+)_(\d+)$")


def parse_line(line):
    """-> nội dung prompt đã bỏ số thứ tự và mốc thời gian đầu dòng"""
    line = _NUM.sub("", line, count=1)
    line = _TIME.sub("", line, count=1)
    return line.strip()


def duration_from_name(stem):
    """'M1002-0_0_6-0_0_14' -> 8.0 (giây). Không đọc được thì trả về None."""
    m = _NAME_TIME.search(stem)
    if not m:
        return None
    a = [int(x) for x in m.groups()]
    start = a[0] * 3600 + a[1] * 60 + a[2]
    end = a[3] * 3600 + a[4] * 60 + a[5]
    return end - start if end > start else None
