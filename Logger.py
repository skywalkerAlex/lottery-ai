class LottoLogger:
    SILENT = False
    
    @staticmethod
    def info(msg): print(f"[\033[94mINFO\033[0m] {msg}")
    @staticmethod
    def success(msg): print(f"[\033[92mSUCCESS\033[0m] {msg}")
    @staticmethod
    def warn(msg): print(f"[\033[93mWARN\033[0m] {msg}")
    @staticmethod
    def error(msg): print(f"[\033[91mERROR\033[0m] {msg}")
    @staticmethod
    def section(title):
        print(f"\n\033[1m{'='*15} {title} {'='*15}\033[0m")
    @staticmethod
    def silent(logLevel, msg):
        if LottoLogger.SILENT:
            return
        match logLevel.lower():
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
            case _:
                print(f"\n[UNKNOWN]\t {msg}\n")
