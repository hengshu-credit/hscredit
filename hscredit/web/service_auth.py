"""按服务校验账密并签发带时间戳的 Bearer 令牌。"""

import hashlib
import hmac
import secrets
from functools import lru_cache

from itsdangerous import BadSignature, TimestampSigner
from pydantic import BaseModel, constr

DEFAULT_USERNAME = "hscredit"
DEFAULT_PASSWORD = "hscreditlab"
TOKEN_LIFETIME = 30 * 60
TOKEN_GRACE = 3 * 60


class ServiceCredentials(BaseModel):
    username: constr(strict=True, strip_whitespace=True, min_length=1, max_length=100)
    password: constr(strict=True, min_length=1, max_length=256)

    class Config:
        extra = "forbid"


def password_digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()


def new_credentials(credentials=None):
    # 每次设置账密都更换独立签名密钥，已签发的令牌随之失效。
    settings = {"signing_key": secrets.token_urlsafe(32)}
    if credentials is not None:
        salt = secrets.token_hex(16)
        settings.update(username=credentials.username, salt=salt, password_hash=password_digest(credentials.password, salt), default_password=credentials.password == DEFAULT_PASSWORD)
    return settings


@lru_cache(maxsize=256)
def _legacy_default_password(salt, digest):
    return hmac.compare_digest(password_digest(DEFAULT_PASSWORD, salt), digest)


def uses_default_password(settings):
    """识别旧服务显式设置过的开发密码；密码轮换时缓存键也随之改变。"""
    if "password_hash" not in settings:
        return True
    if "default_password" in settings:
        return settings["default_password"]
    return _legacy_default_password(settings["salt"], settings["password_hash"])


def credentials_match(settings, credentials):
    if "password_hash" in settings:
        digest = password_digest(credentials.password, settings["salt"])
        password_ok = hmac.compare_digest(digest, settings["password_hash"])
    else:
        password_ok = hmac.compare_digest(credentials.password.encode(), DEFAULT_PASSWORD.encode())
    username = settings.get("username", DEFAULT_USERNAME)
    return hmac.compare_digest(credentials.username.encode(), username.encode()) and password_ok


def signer(metadata):
    return TimestampSigner(metadata["service_auth"]["signing_key"], salt="hscredit-service-" + metadata["id"], digest_method=hashlib.sha256)


def issue_token(metadata):
    token = signer(metadata).sign(secrets.token_urlsafe(24)).decode("ascii")
    return {"access_token": token, "token_type": "Bearer", "expires_in": TOKEN_LIFETIME, "grace_period": TOKEN_GRACE}


def token_issued_at(metadata, authorization):
    """校验当前服务的令牌和宽限期，返回签名内的 UTC 签发时间。"""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token or not metadata.get("service_auth"):
        return None
    try:
        # TimestampSigner 的 max_age 包含上界；第 1980 秒起拒绝旧令牌。
        _, issued_at = signer(metadata).unsign(token.encode(), max_age=TOKEN_LIFETIME + TOKEN_GRACE - 1, return_timestamp=True)
    except BadSignature:
        return None
    return issued_at


def token_valid(metadata, authorization):
    return token_issued_at(metadata, authorization) is not None
