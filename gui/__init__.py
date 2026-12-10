"""GUI applications."""

# 上位机软件版本号 (host-software version). 标定程序和实时显示程序都从这里
# 导入，窗口标题 / 启动日志 / 录制元数据统一显示同一个版本。
# 同步 release-info.json 中的 gui_version；SDK 和发行包各自计版。
APP_VERSION = "2.2.14"


def versioned_window_title(page_name: str) -> str:
    """Append the desktop and SDK versions in the user edition's format."""
    from sdk import get_version

    return f"{page_name} V{APP_VERSION} (SDK v{get_version()})"
