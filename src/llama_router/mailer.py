"""Outgoing email through the SMTP server in ``LLAMA_ROUTER_SMTP_*``."""

from __future__ import annotations

import asyncio
import re
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid, parseaddr

from .config import settings

TIMEOUT_S = 30.0
MAX_ADDRESS_LENGTH = 254
_ADDRESS = re.compile(
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*"
)


def configured() -> bool:
    return bool(settings.smtp_host)


def valid_address(value: str) -> bool:
    """One plain address: no display name, list or line break."""
    return len(value) <= MAX_ADDRESS_LENGTH and bool(_ADDRESS.fullmatch(value))


def compose(to: str, subject: str, body: str) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = settings.smtp_from
    msg["To"] = to
    msg["Subject"] = subject
    msg["Date"] = formatdate()
    domain = parseaddr(settings.smtp_from)[1].rpartition("@")[2]
    msg["Message-ID"] = make_msgid(domain=domain)
    # Asks mail systems not to answer with out-of-office replies.
    msg["Auto-Submitted"] = "auto-generated"
    msg.set_content(body)
    return msg


def _deliver(msg: EmailMessage) -> None:
    host, port = settings.smtp_host, settings.smtp_port
    server: smtplib.SMTP
    if settings.smtp_security == "tls":
        server = smtplib.SMTP_SSL(
            host, port, timeout=TIMEOUT_S, context=ssl.create_default_context()
        )
    else:
        server = smtplib.SMTP(host, port, timeout=TIMEOUT_S)
    with server:
        if settings.smtp_security == "starttls":
            server.starttls(context=ssl.create_default_context())
        if settings.smtp_username:
            server.login(settings.smtp_username, settings.smtp_password)
        server.send_message(msg)


async def send(to: str, subject: str, body: str) -> None:
    """Send a plain-text email; raises OSError (smtplib's errors included) or
    ValueError when it cannot."""
    await asyncio.to_thread(_deliver, compose(to, subject, body))
