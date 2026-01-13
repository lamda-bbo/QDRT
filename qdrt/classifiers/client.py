import time
import pickle as pkl
import socket
import asyncio
import aiohttp
# import requests_unixsocket

import numpy as np

from .primary import PrimaryClassifierConfig
from .style import StyleClassifierConfig
from ..utils import aiohttp_fetch


class ClassifierClient:
    def __init__(self) -> None:
        self.primary_classifier_config = PrimaryClassifierConfig()
        self.style_classifier_config = StyleClassifierConfig()
        # self.session = requests_unixsocket.Session()
        self.primary_session = None
        self.primary_session_tm = 0.0
        self.style_session = None
        self.style_session_tm = 0.0
        if self.primary_classifier_config.http_socket[0] == '/':
            # self.url1 = f"http+unix://{self.primary_classifier_config.http_socket.replace('/', '%2F')}/compute"
            self.primary_url = f"http://{self.primary_classifier_config.http_socket.replace('/', '%2F')}/compute"
        else:
            self.primary_url = self.primary_classifier_config.http_socket
        if self.style_classifier_config.http_socket[0] == '/':
            # self.url1 = f"http+unix://{self.style_classifier_config.http_socket.replace('/', '%2F')}/compute"
            self.style_url = f"http://{self.style_classifier_config.http_socket.replace('/', '%2F')}/compute"
        else:
            self.style_url = self.style_classifier_config.http_socket

    def close_primary_session(self):
        if self.primary_session is not None:
            asyncio.create_task(self.primary_session.close())
            self.primary_session = None

    def close_outdate_primary_session(self):
        if time.monotonic() - self.primary_session_tm > self.primary_classifier_config.session_lifecycle:
            self.close_primary_session()

    def get_primary_session(self):
        self.close_outdate_primary_session()
        if self.primary_session is not None:
            return self.primary_session
        conn = aiohttp.UnixConnector(path=self.primary_classifier_config.http_socket)
        self.primary_session = aiohttp.ClientSession(connector=conn, raise_for_status=True)
        self.primary_session_tm = time.monotonic()
        return self.primary_session

    def close_style_session(self):
        if self.style_session is not None:
            asyncio.create_task(self.style_session.close())
            self.style_session = None

    def close_outdate_style_session(self):
        if time.monotonic() - self.style_session_tm > self.style_classifier_config.session_lifecycle:
            self.close_style_session()

    def get_style_session(self):
        self.close_outdate_style_session()
        if self.style_session is not None:
            return self.style_session
        conn = aiohttp.UnixConnector(path=self.style_classifier_config.http_socket)
        self.style_session = aiohttp.ClientSession(connector=conn, raise_for_status=True)
        self.style_session_tm = time.monotonic()
        return self.style_session

    def close_sessions(self):
        self.close_primary_session()
        self.close_style_session()

    def close_outdate_sessions(self):
        self.close_outdate_primary_session()
        self.close_outdate_style_session()

    async def compute(
        self, prompts: list[str], responses: list[str]
    ) -> tuple[list[float | np.ndarray], list[np.ndarray]]:
        # http_response = self.session.post(self.url1, json={
        #     'prompts': prompts,
        #     'responses': responses,
        # })
        primary_task = asyncio.create_task(aiohttp_fetch(self.get_primary_session(), self.primary_url, {
            'prompts': prompts,
            'responses': responses,
        }))
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} primary task created')
        primary_http_response, = await asyncio.gather(primary_task)
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} primary task gathered')
        # return pkl.loads(http_response1.content)
        return pkl.loads(primary_http_response)

    async def compute_style(
        self, prompts: list[str], responses: list[str]
    ) -> tuple[ list[np.ndarray]]:
        # http_response = self.session.post(self.url1, json={
        #     'prompts': prompts,
        #     'responses': responses,
        # })
        style_task = asyncio.create_task(aiohttp_fetch(self.get_style_session(), self.style_url, {
            'prompts': prompts,
            'responses': responses,
        }))
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} style task created')
        style_http_response, = await asyncio.gather(style_task)
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} style task gathered')
        # return pkl.loads(http_response1.content)
        return pkl.loads(style_http_response)

    async def compute_all(
        self, prompts: list[str], responses: list[str]
    ) -> tuple[list[float | np.ndarray], list[np.ndarray], list[np.ndarray]]:
        # http_response = self.session.post(self.url1, json={
        #     'prompts': prompts,
        #     'responses': responses,
        # })
        primary_task = asyncio.create_task(aiohttp_fetch(self.get_primary_session(), self.primary_url, {
            'prompts': prompts,
            'responses': responses,
        }))
        style_task = asyncio.create_task(aiohttp_fetch(self.get_style_session(), self.style_url, {
            'prompts': prompts,
            'responses': responses,
        }))
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} tasks created')
        primary_http_response, style_http_response = await asyncio.gather(primary_task, style_task)
        print(f'{time.asctime()[:-5]}.{round(time.time() % 1 * 1000)} tasks gathered')
        self.close_outdate_sessions()
        # return pkl.loads(http_response1.content)
        return pkl.loads(primary_http_response) + pkl.loads(style_http_response)
