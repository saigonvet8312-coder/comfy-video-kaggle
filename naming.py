"""Đọc dòng prompt dạng "1. [00:00.000-00:02.120] nội dung" và mốc thời gian trong tên file."""
import re

_NUM = re.compile(r"^\s*(\d+)[\.\)]\s*")
_TIME = re.compile(r"^\s*\[\s*\d+:\d{1,2}(?:[\.:]\d+)?\s*-\s*\d+:\d{1,2}(?:[\.:]\d+)?\s*\]\s*")
# tên file dạng M1001-0_0_0-0_6_14 (phút_giây_phầntrămgiây)
_NAME_TIME = re.compile(r"-(\d+)_(\d+)_(\d+)-(\d+)_(\d+)_(\d+)$")


def parse_line(line):
    """-> nội dung prompt đã bỏ số thứ tự và mốc thời gian đầu dòng"""
    line = _NUM.sub("", line, count=1)
    line = _TIME.sub("", line, count=1)
    return line.strip()


def duration_from_name(stem):
    """'M1001-0_0_0-0_6_14' -> 6.14 (giây). Không đọc được thì trả về None."""
    m = _NAME_TIME.search(stem)
    if not m:
        return None
    a = [int(x) for x in m.groups()]
    start = a[0] * 60 + a[1] + a[2] / 100
    end = a[3] * 60 + a[4] + a[5] / 100
    return end - start if end > start else None
