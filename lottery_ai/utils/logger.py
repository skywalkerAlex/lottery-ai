import os


class LottoLogger:
    SILENT = False
    _file_handle = None

    @staticmethod
    def info(msg):
        LottoLogger._log(f"[\033[94mINFO\033[0m] {msg}")

    @staticmethod
    def success(msg):
        LottoLogger._log(f"[\033[92mSUCCESS\033[0m] {msg}")

    @staticmethod
    def warn(msg):
        LottoLogger._log(f"[\033[93mWARN\033[0m] {msg}")

    @staticmethod
    def error(msg):
        LottoLogger._log(f"[\033[91mERROR\033[0m] {msg}")

    @staticmethod
    def section(title):
        LottoLogger._log(f"\n\033[1m{'='*15} {title} {'='*15}\033[0m")

    @staticmethod
    def table(msg):
        LottoLogger._log(msg)

    @staticmethod
    def result(msg):
        LottoLogger._log(f"\033[1;93m{msg}\033[0m")

    @staticmethod
    def separator(char="-", length=110):
        LottoLogger._log(char * length)

    @staticmethod
    def silent(log_level, msg):
        if LottoLogger.SILENT:
            return
        match log_level.lower():
            case "info":
                LottoLogger.info(msg)
            case "success":
                LottoLogger.success(msg)
            case "warn":
                LottoLogger.warn(msg)
            case "error":
                LottoLogger.error(msg)
            case "section":
                LottoLogger.section(msg)
            case "table":
                LottoLogger.table(msg)
            case "result":
                LottoLogger.result(msg)
            case _:
                LottoLogger._log(f"[UNKNOWN] {msg}")

    @staticmethod
    def _log(msg):
        print(msg)
        if LottoLogger._file_handle:
            clean = LottoLogger._strip_ansi(msg)
            LottoLogger._file_handle.write(clean + "\n")

    @staticmethod
    def _strip_ansi(text):
        import re
        return re.sub(r'\033\[[0-9;]*m', '', text)

    @staticmethod
    def open_file(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        LottoLogger._file_handle = open(path, 'w', encoding='utf-8')

    @staticmethod
    def close_file():
        if LottoLogger._file_handle:
            LottoLogger._file_handle.close()
            LottoLogger._file_handle = None
