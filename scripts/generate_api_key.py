"""Генерация криптографически стойкого API ключа."""
import secrets
import sys


def main(n: int = 1) -> None:
    for _ in range(n):
        key = secrets.token_urlsafe(32)
        print(key)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(count)
