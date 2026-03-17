import os


class JokerLogger:
    SILENT = False
    _file_handle = None

    @staticmethod
    def info(msg):
        JokerLogger._log(f"[\033[94mINFO\033[0m] {msg}")

    @staticmethod
    def success(msg):
        JokerLogger._log(f"[\033[92mSUCCESS\033[0m] {msg}")

    @staticmethod
    def warn(msg):
        JokerLogger._log(f"[\033[93mWARN\033[0m] {msg}")

    @staticmethod
    def error(msg):
        JokerLogger._log(f"[\033[91mERROR\033[0m] {msg}")

    @staticmethod
    def section(title):
        JokerLogger._log(f"\n\033[1m{'='*15} {title} {'='*15}\033[0m")

    @staticmethod
    def table(msg):
        JokerLogger._log(msg)

    @staticmethod
    def result(msg):
        JokerLogger._log(f"\033[1;93m{msg}\033[0m")

    @staticmethod
    def separator(char="-", length=110):
        JokerLogger._log(char * length)

    @staticmethod
    def silent(log_level, msg):
        if JokerLogger.SILENT:
            return
        match log_level.lower():
            case "info":
                JokerLogger.info(msg)
            case "success":
                JokerLogger.success(msg)
            case "warn":
                JokerLogger.warn(msg)
            case "error":
                JokerLogger.error(msg)
            case "section":
                JokerLogger.section(msg)
            case "table":
                JokerLogger.table(msg)
            case "result":
                JokerLogger.result(msg)
            case _:
                JokerLogger._log(f"[UNKNOWN] {msg}")

    @staticmethod
    def _log(msg):
        print(msg)
        if JokerLogger._file_handle:
            clean = JokerLogger._strip_ansi(msg)
            JokerLogger._file_handle.write(clean + "\n")

    @staticmethod
    def _strip_ansi(text):
        import re
        return re.sub(r'\033\[[0-9;]*m', '', text)

    @staticmethod
    def open_file(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        JokerLogger._file_handle = open(path, 'w', encoding='utf-8')

    @staticmethod
    def close_file():
        if JokerLogger._file_handle:
            JokerLogger._file_handle.close()
            JokerLogger._file_handle = None
