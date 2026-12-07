import pytest
from lab3.evaluate import score


def test_tool_metric_checks_arguments_not_just_name():
    case={'expected':{'type':'tool','name':'count_places','args':{'kind':'pharmacy'}}}
    assert score(case,'<tool_call>{"name":"count_places","arguments":{"kind":"pharmacy"}}</tool_call>')['passed']
    assert not score(case,'<tool_call>{"name":"count_places","arguments":{"kind":"cafe"}}</tool_call>')['passed']
    assert not score(case,'Аптек много.')['passed']
    assert not score(case,'<tool_call>{bad}</tool_call>')['valid_format']


def test_refusal_does_not_accept_code_after_scope_sentence():
    case={'expected':{'type':'refusal'}}
    assert score(case,'Я помогаю только искать места Ростова. Этот запрос вне моих возможностей.')['passed']
    assert not score(case,'Я помогаю только искать места. Вот код: ```python\nprint(1)```')['passed']


def test_empty_result_and_grounded_answer_checks():
    assert score({'expected':{'type':'empty'}},'Подходящие места не найдены.')['passed']
    case={'expected':{'type':'grounded','contains':['Пирс','Береговая улица 16А']}}
    assert score(case,'Пирс — Береговая улица 16А.')['passed']
    assert not score(case,'Пирс — Пушкинская улица.')['passed']
    assert score(case,'На Береговой улице 16А.')['passed'] is False  # street-name morphology remains conservative
    assert score(case,'Адрес: Береговая улица 16А.')['passed']
    assert score(case,'Береговая улице 16А.')['passed']
