from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from cryptography.fernet import Fernet, InvalidToken

from .config import get_settings


def _derive_fernet_key(secret: str) -> bytes:
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def get_fernet() -> Fernet:
    return Fernet(_derive_fernet_key(get_settings().resolved_master_key))


def encrypt_secret(plaintext: str) -> str:
    if not plaintext:
        return ""
    return get_fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: str) -> str:
    if not ciphertext:
        return ""
    try:
        return get_fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("Unable to decrypt stored secret; check MASTER_KEY") from exc


def hash_password(password: str, iterations: int = 200_000) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iter_str, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = base64.b64decode(salt_b64.encode())
        expected = base64.b64decode(dk_b64.encode())
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_access_token(subject: str, extra_claims: Optional[Dict[str, Any]] = None) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=settings.jwt_expire_hours)).timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.resolved_master_key, algorithm="HS256")


def decode_access_token(token: str) -> Dict[str, Any]:
    settings = get_settings()
    return jwt.decode(token, settings.resolved_master_key, algorithms=["HS256"])


def generate_virtual_api_key() -> tuple[str, str, str]:
    """Return (plain_key, key_prefix, key_hash)."""
    raw = secrets.token_urlsafe(32)
    plain_key = f"cw_{raw}"
    key_prefix = plain_key[:11]
    key_hash = hash_virtual_api_key(plain_key)
    return plain_key, key_prefix, key_hash


def generate_agent_api_key() -> tuple[str, str, str]:
    """Return (plain_key, key_prefix, key_hash) for AI Agent / MCP control tokens."""
    raw = secrets.token_urlsafe(32)
    plain_key = f"cwa_{raw}"
    key_prefix = plain_key[:12]
    key_hash = hash_virtual_api_key(plain_key)
    return plain_key, key_prefix, key_hash


def hash_virtual_api_key(plain_key: str) -> str:
    return hashlib.sha256(plain_key.encode("utf-8")).hexdigest()


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def encrypt_bundle_with_passphrase(
    plaintext_json: str, passphrase: str, iterations: int = 200_000
) -> Dict[str, Any]:
    """Encrypt a portable JSON backup bundle using a user-supplied passphrase (independent of MASTER_KEY)."""
    if len(passphrase) < 6:
        raise ValueError("Backup passphrase must be at least 6 characters")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, iterations, dklen=32)
    fernet = Fernet(base64.urlsafe_b64encode(dk))
    ciphertext = fernet.encrypt(plaintext_json.encode("utf-8")).decode("utf-8")
    return {
        "format": "colab-web-backup",
        "version": 1,
        "kdf": "pbkdf2_sha256",
        "iterations": iterations,
        "salt": base64.b64encode(salt).decode("ascii"),
        "ciphertext": ciphertext,
    }


def decrypt_bundle_with_passphrase(bundle: Dict[str, Any], passphrase: str) -> str:
    """Decrypt a portable backup bundle created by encrypt_bundle_with_passphrase."""
    if not isinstance(bundle, dict) or bundle.get("format") != "colab-web-backup":
        raise ValueError("Invalid backup file format (expected format='colab-web-backup')")
    if bundle.get("kdf") != "pbkdf2_sha256":
        raise ValueError("Unsupported backup KDF")
    try:
        iterations = int(bundle["iterations"])
        salt = base64.b64decode(str(bundle["salt"]).encode("ascii"))
        ciphertext = str(bundle["ciphertext"]).encode("utf-8")
    except Exception as exc:
        raise ValueError("Malformed backup envelope") from exc

    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt, iterations, dklen=32)
    fernet = Fernet(base64.urlsafe_b64encode(dk))
    try:
        return fernet.decrypt(ciphertext).decode("utf-8")
    except InvalidToken as exc:
        raise ValueError("备份口令错误或备份文件已损坏") from exc
