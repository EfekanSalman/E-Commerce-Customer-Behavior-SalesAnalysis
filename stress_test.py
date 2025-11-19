import requests
import random
import time
import concurrent.futures

# API URL (running via Docker on port 8000)
API_URL = "http://127.0.0.1:8000/predict"


# Dummy Data Generator (Random customer behavior)
def generate_dummy_data():
    devices = ["Mobile", "Desktop", "Tablet"]
    payments = ["Credit Card", "Digital Wallet", "Bank Transfer"]
    cities = ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya"]
    genders = ["Male", "Female"]
    categories = ["Electronics", "Fashion", "Home & Garden", "Books", "Beauty"]

    return {
        "age": random.randint(18, 70),
        "gender": random.choice(genders),
        "city": random.choice(cities),
        "product_category": random.choice(categories),
        "unit_price": round(random.uniform(50, 5000), 2),
        "quantity": random.randint(1, 5),
        "discount_amount": round(random.uniform(0, 200), 2),
        "total_amount": round(random.uniform(100, 10000), 2),
        "payment_method": random.choice(payments),
        "device_type": random.choice(devices),
        "session_duration_minutes": round(random.uniform(1, 60), 1),
        "pages_viewed": random.randint(1, 30),
        "delivery_time_days": random.randint(1, 15)
    }


def send_request(request_id):
    """Send a single request and measure its duration"""
    data = generate_dummy_data()
    start_time = time.time()

    try:
        response = requests.post(API_URL, json=data)
        elapsed = time.time() - start_time

        if response.status_code == 200:
            result = response.json()
            return f"✅ Req {request_id}: Rating {result['predicted_rating']} | ⏱️ {elapsed:.4f}s"
        else:
            return f"❌ Req {request_id}: Error {response.status_code} | {response.text}"
    except Exception as e:
        return f"💥 Req {request_id}: Failed connection - {str(e)}"


def run_stress_test(total_requests=50, concurrency=10):
    print(f"🚀 Starting: {total_requests} requests, {concurrency} concurrent user simulation...")
    start_time = time.time()

    # Send parallel requests using ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(send_request, i) for i in range(total_requests)]

        for future in concurrent.futures.as_completed(futures):
            print(future.result())

    total_time = time.time() - start_time
    print(f"\n🏁 Test Finished! Total Time: {total_time:.2f}s")
    print(f"⚡ Average Speed: {total_requests / total_time:.2f} req/sec")


if __name__ == "__main__":
    # Optional small wait to ensure Docker fully starts
    time.sleep(1)
    run_stress_test()
