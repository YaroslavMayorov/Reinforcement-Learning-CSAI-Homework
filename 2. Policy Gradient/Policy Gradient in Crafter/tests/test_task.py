import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import utils

# Registering the test case
class TestCase(unittest.TestCase):
    pass

# Checking the task
status = utils.checker.check_code_task()

# Registering tests from the test case
utils.checker.build_tests_from_status(TestCase, status)
