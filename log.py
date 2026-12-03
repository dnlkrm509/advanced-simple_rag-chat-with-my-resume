class Color:
    PURPLE = "\033[95m"
    CYAN = "\033[96m"
    DARKCYAN = "\033[36m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"


def log_info(message: str, color: str = Color.CYAN):
    """Log info message with color"""
    print(f"{color}{message}{Color.END}")


def log_success(message: str):
    """Log success message in green"""
    print(f"{Color.GREEN}{message}{Color.END}")


def log_error(message: str):
    """Log error message in red"""
    print(f"{Color.RED}{message}{Color.END}")


def log_warning(message: str):
    """Log warning message in yellow"""
    print(f"{Color.YELLOW}{message}{Color.END}")


def log_header(message: str):
    """Log header message with emphasis"""
    print(f"\n{Color.BOLD}{Color.PURPLE}{'=' * 60}{Color.END}")
    print(f"{Color.BOLD}{Color.PURPLE}{message}{Color.END}")
    print(f"{Color.BOLD}{Color.PURPLE}{'=' * 60}{Color.END}\n")