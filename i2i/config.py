"""Параметры решения. Время в секундах относительно момента отсечения датасета (t = 0)."""
from __future__ import annotations

from dataclasses import dataclass

DAY = 86_400
VIEW, FAV, MSG = 0, 1, 2
EVENT_CODES = {"view": VIEW, "favorite": FAV, "first_text_message": MSG}
K_ANSWER = 10  # объявлений в ответе на запрос
K_CAND = 100   # бюджет кандидатов на запрос: именно для него считается Recall@100


@dataclass(frozen=True)
class Config:
    seed: int = 42

    # Геометрия задачи: анкор виден в последние 6 часов до отсечения,
    # релевантно первое сообщение продавцу в течение 24 часов после него
    anchor_window_s: int = 6 * 3600
    target_window_s: int = DAY

    # Виртуальные отсечения T = -days_back * DAY; валидация строго позже обучения
    train_days_back: tuple[int, ...] = (3, 2)
    val_days_back: int = 1
    n_requests_train: int = 40_000   # на каждое обучающее отсечение
    n_requests_val: int = 20_000
    chunk_size: int = 20_000         # запросов в одной пачке признаков, ограничивает память

    own_k: int = 40
    covis_k: int = 35
    pop_loc_k: int = 15
    pop_k: int = 10
    covis_max_users: int = 100       # последних пользователей на анкор для ко-встречаемости
    pop_window_days: int = 7
    w_fav: float = 3.0               # вес избранного и сообщения относительно просмотра
    w_msg: float = 10.0

    loss: str = "YetiRank"           # QueryRMSE примерно втрое быстрее, но чуть хуже
    iterations: int = 800
    depth: int = 6
    learning_rate: float = 0.08
    early_stopping: int = 60
    thread_count: int = 4

    def __post_init__(self):
        budget = self.own_k + self.covis_k + self.pop_loc_k + self.pop_k
        if budget > K_CAND:
            raise ValueError(f"бюджет кандидатов {budget} больше K_CAND={K_CAND}")
