"""
Сквозное тестирование Airsoft ML API.

Использование:
    # Сначала запустить сервер:
    #   uvicorn src.api.main:app --reload
    #
    python scripts/test_api.py [--url http://localhost:8000] [--key ваш-api-ключ]
"""
import argparse
import json
import sys

try:
    import httpx
except ImportError:
    print("httpx не установлен: pip install httpx")
    sys.exit(1)

DEFAULT_URL = "http://localhost:8000"


def test_health(client: httpx.Client, base: str) -> bool:
    resp = client.get(f"{base}/api/v1/health")
    print(f"\n[Здоровье сервера] {resp.status_code}")
    data = resp.json()
    print(json.dumps(data, ensure_ascii=False, indent=2))
    ok = resp.status_code == 200 and data.get("models_loaded")
    if not ok:
        print("ОШИБКА: модели не загружены или сервер недоступен")
    return ok


def test_predict(client: httpx.Client, base: str, key: str) -> None:
    cases = [
        {
            "name": "Винтовка + жилет",
            "body": {
                "post_id": "test-001",
                "text": "Продаю новую страйкбольную винтовку ASG и тактический жилет. В отличном состоянии.",
            },
        },
        {
            "name": "АК (только текст)",
            "body": {
                "post_id": "test-002",
                "text": "Продам привод AK74 от LCT, все сток, 10 игр. Екб, пересыл.",
            },
        },
        {
            "name": "Пистолет (Glock)",
            "body": {
                "post_id": "test-003",
                "text": "Продам газовый пистолет WE Glock 17, 2 магазина. Москва.",
            },
        },
        {
            "name": "Снаряжение (шлем + подсумок)",
            "body": {
                "post_id": "test-004",
                "text": "Тактический шлем FAST SF + подсумок молли в комплекте. 8000р, пересыл.",
            },
        },
        {
            "name": "Пулемёт",
            "body": {
                "post_id": "test-005",
                "text": "Продаю пулемет M249 SAW от A&K, один магазин, слегка б/у.",
            },
        },
        {
            "name": "Запасной вариант (нет ключевых слов)",
            "body": {
                "post_id": "test-006",
                "text": "продам кавер в мультике на 6б47 от стич профи 2500 Екб Пересыл",
            },
        },
        {
            "name": "Нет текста — только фото",
            "body": {
                "post_id": "test-007",
                "photos": [{"photo_id": "img1", "url": "https://example.com/fake.jpg"}],
            },
        },
        {
            "name": "Ошибка валидации (нет текста и фото)",
            "body": {"post_id": "test-008"},
            "expect_error": True,
        },
    ]

    headers = {"X-API-Key": key}
    for case in cases:
        resp = client.post(
            f"{base}/api/v1/predict",
            json=case["body"],
            headers=headers,
            timeout=30,
        )
        expect_error = case.get("expect_error", False)
        ok_status = resp.status_code in (200,) if not expect_error else resp.status_code in (422, 400)
        status_icon = "OK" if ok_status else "FAIL"
        print(f"\n[{status_icon}] [{resp.status_code}] {case['name']}")
        try:
            data = resp.json()
            if resp.status_code == 200:
                for pred in data.get("predictions", []):
                    print(
                        f"  {pred['object_id']}. {pred['category']} / {pred['subcategory']}"
                        f"  conf={pred['confidence']:.3f}  src={pred['source']}"
                        f"  photos={pred['photo_ids']}"
                    )
                if data.get("failed_photos"):
                    print(f"  failed_photos: {data['failed_photos']}")
                print(f"  время: {data.get('processing_time_ms')}мс")
            else:
                print(f"  detail: {data.get('detail', data)}")
        except Exception as exc:
            print(f"  [ошибка парсинга]: {exc}")


def test_auth(client: httpx.Client, base: str) -> None:
    resp = client.post(f"{base}/api/v1/predict", json={"post_id": "x", "text": "test"})
    print(f"\n[Без ключа] {resp.status_code} — ожидается 401: {'OK' if resp.status_code == 401 else 'FAIL'}")
    resp2 = client.post(
        f"{base}/api/v1/predict",
        json={"post_id": "x", "text": "test"},
        headers={"X-API-Key": "wrong-key-xxx"},
    )
    print(f"[Неверный ключ] {resp2.status_code} — ожидается 403: {'OK' if resp2.status_code == 403 else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--key", default=None)
    args = parser.parse_args()

    if not args.key:
        try:
            import dotenv, os
            dotenv.load_dotenv()
            keys = os.getenv("API_KEYS", "")
            args.key = keys.split(",")[0].strip()
        except ImportError:
            pass

    if not args.key:
        print("ОШИБКА: укажите --key или задайте API_KEYS в .env")
        sys.exit(1)

    print(f"Тестирование {args.url}, ключ={args.key[:8]}...")

    with httpx.Client(base_url=args.url, timeout=30) as client:
        if not test_health(client, args.url):
            print("\nСервер не готов. Запустите: uvicorn src.api.main:app --reload")
            sys.exit(1)

        test_auth(client, args.url)
        test_predict(client, args.url, args.key)

    print("\nТестирование завершено.")


if __name__ == "__main__":
    main()
