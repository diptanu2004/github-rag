import sys
import traceback

def test_api():
    try:
        import requests
        import time
        url = 'http://localhost:8000/chat/'
        chat_id = 'test-conv-03'

        print('--- TURN 1 ---')
        req1 = {'query': 'What is repository indexing?', 'chat_id': chat_id}
        res1 = requests.post(url, json=req1)
        if res1.status_code != 200:
            print(f"Error {res1.status_code}: {res1.text}")
        else:
            print(res1.json()['answer'][:200])

        time.sleep(5)
        print('\n--- TURN 2 ---')
        req2 = {'query': 'Can you summarize that?', 'chat_id': chat_id}
        res2 = requests.post(url, json=req2)
        if res2.status_code != 200:
            print(f"Error {res2.status_code}: {res2.text}")
        else:
            print(res2.json()['answer'][:200])

        time.sleep(5)
        print('\n--- TURN 3 ---')
        req3 = {'query': 'What about embeddings?', 'chat_id': chat_id}
        res3 = requests.post(url, json=req3)
        if res3.status_code != 200:
            print(f"Error {res3.status_code}: {res3.text}")
        else:
            print(res3.json()['answer'][:200])
    except Exception as e:
        traceback.print_exc()

if __name__ == '__main__':
    # enforce utf8 stdout
    sys.stdout.reconfigure(encoding='utf-8')
    test_api()
