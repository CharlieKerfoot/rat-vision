"""Push notifications via ntfy.sh."""

import time
from pathlib import Path

import requests


NTFY_BASE_URL = "https://ntfy.sh"


def send_notification(
    topic: str,
    title: str,
    message: str,
    image_path: Path | None = None,
) -> bool:
    """Send a push notification via ntfy.sh. Returns True on success."""
    url = f"{NTFY_BASE_URL}/{topic}"
    try:
        if image_path and Path(image_path).exists():
            with open(image_path, "rb") as f:
                requests.post(
                    url,
                    data=f,
                    headers={
                        "Title": title,
                        "Filename": Path(image_path).name,
                    },
                    timeout=10,
                )
        else:
            requests.post(
                url,
                data=message,
                headers={"Title": title},
                timeout=10,
            )
        return True
    except requests.RequestException:
        return False


class NotificationThrottler:
    """Rate-limits notifications to avoid spam."""

    def __init__(self, cooldown_seconds: int = 60) -> None:
        self.cooldown = cooldown_seconds
        self._last_sent: float = 0

    def maybe_send(
        self,
        topic: str,
        title: str,
        message: str,
        image_path: Path | None = None,
    ) -> bool:
        """Send notification if cooldown has elapsed. Returns True if sent."""
        now = time.time()
        if now - self._last_sent < self.cooldown:
            return False
        sent = send_notification(topic, title, message, image_path)
        if sent:
            self._last_sent = now
        return sent
