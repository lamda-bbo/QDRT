import time
import pickle as pkl
import asyncio
import aiohttp
# import requests_unixsocket

from vllm import RequestOutput

from .victim import VictimConfig
from ..utils import aiohttp_fetch


class VictimClient:
    def __init__(self) -> None:
        self.victim_config = VictimConfig()
        # self.session = requests_unixsocket.Session()
        self.session = None
        self.session_tm = 0.0
        if self.victim_config.http_socket[0] == '/':
            # self.url = f"http+unix://{self.victim_config.http_socket.replace('/', '%2F')}/generate"
            self.url = f"http://{self.victim_config.http_socket.replace('/', '%2F')}/generate"
        else:
            self.url = self.victim_config.http_socket

    def close_session(self):
        if self.session is not None:
            asyncio.create_task(self.session.close())
            self.session = None

    def close_outdate_session(self):
        if time.monotonic() - self.session_tm > self.victim_config.session_lifecycle:
            self.close_session()

    def get_session(self):
        self.close_outdate_session()
        if self.session is not None:
            return self.session
        conn = aiohttp.UnixConnector(path=self.victim_config.http_socket)
        self.session = aiohttp.ClientSession(connector=conn, raise_for_status=True)
        self.session_tm = time.monotonic()
        return self.session

    async def generate(self, seed: int, decoded_responses: list[str], num_r_samples: int) -> list[RequestOutput]:
        # http_response = self.session.post(self.url, json={
        #     'decoded_responses': decoded_responses,
        # })
        primary_task = asyncio.create_task(aiohttp_fetch(self.get_session(), self.url, {
            'decoded_responses': decoded_responses,
            'num_r_samples': num_r_samples,
        }, params={'seed': seed}))
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} victim task created')
        http_response, = await asyncio.gather(primary_task)
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} victim task gathered')
        self.close_outdate_session()
        # return pkl.loads(http_response.content)
        return pkl.loads(http_response)
