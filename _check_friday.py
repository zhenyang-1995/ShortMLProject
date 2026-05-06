"""检查今天是否是周五，如果是则返回exit code 0，否则返回1"""
import sys
from datetime import date

today = date.today()
if today.weekday() == 4:  # Friday = 4
    sys.exit(0)
else:
    sys.exit(1)
