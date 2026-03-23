"""
Run this each morning before any data download or pipeline run.
Reuses today's access token if already generated, otherwise walks you through login.
"""
import re
from datetime import date
from kiteconnect import KiteConnect
from dotenv import dotenv_values, set_key
from configs import KITE_API_KEY, KITE_API_SECRET

ENV_PATH = ".env"


def get_login_url(kc: KiteConnect) -> str:
    return kc.login_url()


def update_env(key: str, value: str):
    set_key(ENV_PATH, key, value)


def authenticate():
    env = dotenv_values(ENV_PATH)
    today = date.today().isoformat()

    if env.get("KITE_TOKEN_DATE") == today and env.get("KITE_ACCESS_TOKEN"):
        print(f"Access token for {today} already exists.")
        return env["KITE_ACCESS_TOKEN"]

    kc = KiteConnect(api_key=KITE_API_KEY)

    print("\nLog in:")
    print(f"\n  {kc.login_url()}\n")
    print("\nPaste the full redirect URL or just the request_token value:")

    raw = input("> ").strip()

    # Accept either the full URL or just the token
    match = re.search(r"request_token=([A-Za-z0-9]+)", raw)
    request_token = match.group(1) if match else raw

    session = kc.generate_session(request_token, api_secret=KITE_API_SECRET)
    access_token = session["access_token"]

    update_env("KITE_ACCESS_TOKEN", access_token)
    update_env("KITE_TOKEN_DATE", today)

    print(f"\nAccess token saved for {today}.")
    return access_token


if __name__ == "__main__":
    authenticate()
