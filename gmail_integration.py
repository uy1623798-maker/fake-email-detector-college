"""Small Gmail API helpers used by the Streamlit inbox tab."""

import base64
import hashlib
import hmac
import html
import re
import secrets
import time

import requests
from google_auth_oauthlib.flow import Flow


SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
API = "https://gmail.googleapis.com/gmail/v1/users/me"


def client_config(client_id, client_secret):
    return {"web": {"client_id": client_id, "client_secret": client_secret,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token"}}


def make_state(signing_key):
    """Make a short-lived, signed OAuth state value without storing mail data."""
    payload = f"{int(time.time())}.{secrets.token_urlsafe(24)}"
    signature = hmac.new(signing_key.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def valid_state(state, signing_key, max_age=600):
    try:
        timestamp, nonce, signature = state.split(".")
        payload = f"{timestamp}.{nonce}"
        expected = hmac.new(signing_key.encode(), payload.encode(), hashlib.sha256).hexdigest()
        age = time.time() - int(timestamp)
        return 0 <= age <= max_age and hmac.compare_digest(signature, expected)
    except (AttributeError, ValueError):
        return False


def authorization_url(client_id, client_secret, redirect_uri, signing_key):
    flow = Flow.from_client_config(client_config(client_id, client_secret), scopes=[SCOPE], redirect_uri=redirect_uri)
    url, _ = flow.authorization_url(state=make_state(signing_key), access_type="online", prompt="select_account")
    return url


def exchange_code(client_id, client_secret, redirect_uri, code, state):
    flow = Flow.from_client_config(client_config(client_id, client_secret), scopes=[SCOPE], redirect_uri=redirect_uri, state=state)
    flow.fetch_token(code=code)
    return flow.credentials.token


def gmail_get(token, path, params=None):
    response = requests.get(f"{API}/{path}", headers={"Authorization": f"Bearer {token}"}, params=params, timeout=25)
    response.raise_for_status()
    return response.json()


def list_messages(token, page_token=None, page_size=50):
    params = {"maxResults": page_size, "includeSpamTrash": "true"}
    if page_token:
        params["pageToken"] = page_token
    return gmail_get(token, "messages", params)


def decode_part(data):
    if not data:
        return ""
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")


def body_text(payload):
    """Prefer plain text; fall back to HTML with tags removed."""
    parts = [payload] + list(payload.get("parts", []))
    for part in list(parts):
        parts.extend(part.get("parts", []))
    for part in parts:
        if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
            return decode_part(part["body"]["data"])
    for part in parts:
        if part.get("mimeType") == "text/html" and part.get("body", {}).get("data"):
            return re.sub(r"<[^>]+>", " ", html.unescape(decode_part(part["body"]["data"])))
    return ""


def message_details(message):
    headers = {item["name"].lower(): item["value"] for item in message.get("payload", {}).get("headers", [])}
    return {"id": message["id"], "from": headers.get("from", "Unknown sender"),
            "subject": headers.get("subject", "(No subject)"), "date": headers.get("date", ""),
            "body": body_text(message.get("payload", {})) or message.get("snippet", ""),
            "gmail_labels": message.get("labelIds", [])}


def model_reasons(model, vectorizer, feature_row, prediction, limit=4):
    """Show terms that pushed a linear model toward its predicted class."""
    classifiers = getattr(model, "calibrated_classifiers_", None)
    estimators = [getattr(item, "estimator", None) for item in classifiers] if classifiers else [model]
    coefficients = [item.coef_[0] for item in estimators if item is not None and hasattr(item, "coef_")]
    if not coefficients:
        return []
    weights = sum(coefficients) / len(coefficients)
    contributions = feature_row.multiply(weights).toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    indices = [i for i in feature_row.indices if contributions[i] * (1 if prediction == 1 else -1) > 0]
    indices.sort(key=lambda i: abs(contributions[i]), reverse=True)
    return [str(feature_names[i]) for i in indices[:limit]]
