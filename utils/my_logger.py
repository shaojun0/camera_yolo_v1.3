import logging.config
import os

# 确保日志文件夹存在
LOG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "logs"
)
os.makedirs(LOG_DIR, exist_ok=True)

class StreamsPollingFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        # 只过滤 "GET /streams HTTP" 这种轮询请求，其他 /streams/xxx 不受影响
        return "GET /streams HTTP" not in msg

# 纯原生的配置字典
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s - [%(filename)s:line:%(lineno)d] - %(levelname)s - %(message)s"
        },
    },
    "filters": {
        "streams_polling": {
            "()": StreamsPollingFilter,
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "standard",
            "filters": ["streams_polling"],
        },
        "file": {
            "class": "logging.handlers.TimedRotatingFileHandler",
            "level": "INFO",
            "formatter": "standard",
            "filename": os.path.join(LOG_DIR, "app.log"),
            "when": "MIDNIGHT",
            "interval": 1,
            "backupCount": 30,
            "encoding": "utf-8",
            "filters": ["streams_polling"],
        },
    },
    "loggers": {
        "": {
            "handlers": ["console", "file"],
            "level": "INFO",
            "propagate": False,
        },
        "pika": {
            "level": "WARNING",
            "handlers": ["console", "file"],
            "propagate": False,
        },
        "pika.adapters": {
            "level": "WARNING",
            "handlers": ["console", "file"],
            "propagate": False,
        },
        "uvicorn": {
            "level": "INFO",
            "handlers": ["console"],
            "propagate": False,
        },
        "uvicorn.access": {
            "level": "INFO",
            "handlers": ["console", "file"],
            "filters": ["streams_polling"],
            "propagate": False,
        },
    },
}


def setup_logger():
    # 直接一行代码注入配置，Python 原生底层会帮你处理好单例和并发锁
    logging.config.dictConfig(LOGGING_CONFIG)
    return logging.getLogger()

