"""通过公开账密接口取得测试服务的预测令牌。"""


def service_token(client, service, username="hscredit", password="hscreditlab"):
    response = client.post(f"/services/{service['id']}/token", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["data"]["access_token"]
