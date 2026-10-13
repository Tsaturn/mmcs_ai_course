"""Ten deterministic evaluation prompts with expected first tool and arguments."""
TASKS = [
 {"id":"T01","question":"Сколько аптек в городе?","expected_tool":"count_places","expected_arguments":{"kind":"pharmacy"}},
 {"id":"T02","question":"Покажи аптеки на Большой Садовой.","expected_tool":"find_places","expected_arguments":{"kind":"pharmacy","street":"Большая Садовая"}},
 {"id":"T03","question":"Какие кафе есть в базе?","expected_tool":"find_places","expected_arguments":{"kind":"cafe"}},
 {"id":"T04","question":"Сколько музеев в городе?","expected_tool":"count_places","expected_arguments":{"kind":"museum"}},
 {"id":"T05","question":"Найди парк поблизости от координат 47.222, 39.718.","expected_tool":"nearest_place","expected_arguments":{"lat":47.222,"lon":39.718,"kind":"park"}},
 {"id":"T06","question":"Покажи аптеки на Пушкинской.","expected_tool":"find_places","expected_arguments":{"kind":"pharmacy","street":"Пушкинская"}},
 {"id":"T07","question":"Сколько парков есть в базе?","expected_tool":"count_places","expected_arguments":{"kind":"park"}},
 {"id":"T08","question":"Найди ближайшее кафе к 47.221, 39.719.","expected_tool":"nearest_place","expected_arguments":{"lat":47.221,"lon":39.719,"kind":"cafe"}},
 {"id":"T09","question":"Найди аптеку и сообщи её часы работы и телефон.","expected_tool":"find_places","expected_arguments":{"kind":"pharmacy"}},
 {"id":"T10","question":"Перечисли музеи на улице Шаумяна.","expected_tool":"find_places","expected_arguments":{"kind":"museum","street":"Шаумяна"}},
]
