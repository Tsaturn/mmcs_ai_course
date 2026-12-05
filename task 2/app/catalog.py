"""Russian presentation and completeness rules; original OSM records stay intact."""
import re

HOURS_LABELS = {'Mo':'Пн','Tu':'Вт','We':'Ср','Th':'Чт','Fr':'Пт','Sa':'Сб','Su':'Вс',
                'PH':'Праздники','SH':'Школьные каникулы','off':'выходной','closed':'закрыто'}

def russian_hours(value):
    if not value:
        return value
    return re.sub(r'\b(Mo|Tu|We|Th|Fr|Sa|Su|PH|SH|off|closed)\b',
                  lambda match:HOURS_LABELS[match.group()],value)

KINDS = {
 'hairdresser':'Парикмахерская','beauty':'Салон красоты','outpost':'Пункт выдачи заказов',
 'fuel':'АЗС','car_repair':'Автосервис','car_wash':'Автомойка','car_parts':'Автозапчасти',
 'car':'Автосалон','tyres':'Шины','clothes':'Одежда','shoes':'Обувь','mobile_phone':'Мобильные телефоны',
 'electronics':'Электроника','computer':'Компьютеры','company':'Компания','office':'Офис',
 'clinic':'Клиника','doctors':'Медицинский центр','dentist':'Стоматология','hospital':'Больница',
 'kindergarten':'Детский сад','school':'Школа','university':'Университет','college':'Колледж',
 'playground':'Детская площадка','attraction':'Достопримечательность','sports_centre':'Спортивный центр',
 'fitness_centre':'Фитнес-центр','swimming_pool':'Бассейн','stadium':'Стадион','atm':'Банкомат',
 'alcohol':'Алкогольные напитки','butcher':'Мясной магазин','cosmetics':'Косметика','furniture':'Мебель',
 'hardware':'Хозяйственный магазин','doityourself':'Товары для ремонта','jewelry':'Ювелирный магазин',
 'marketplace':'Рынок','mall':'Торговый центр','pub':'Паб','bar':'Бар','optician':'Оптика',
 'greengrocer':'Овощи и фрукты','florist':'Цветы','bookmaker':'Букмекерская контора','lawyer':'Юридические услуги',
 'kiosk':'Киоск','stationery':'Канцелярские товары','pawnbroker':'Ломбард','estate_agent':'Агентство недвижимости',
 'veterinary':'Ветеринарная клиника','travel_agency':'Турагентство','travel_agent':'Турагентство',
 'sports':'Спортивные товары','library':'Библиотека','books':'Книжный магазин','power_tools':'Инструменты',
 'chemist':'Бытовая химия','seafood':'Рыба и морепродукты','nightclub':'Ночной клуб','toys':'Игрушки',
 'guest_house':'Гостевой дом','hostel':'Хостел','outdoor':'Товары для отдыха','tobacco':'Табачный магазин',
 'e-cigarette':'Электронные сигареты','variety_store':'Магазин разных товаров','houseware':'Товары для дома',
 'dry_cleaning':'Химчистка','coffee':'Кофе','tea':'Чай','fashion':'Модная одежда','tiles':'Плитка',
 'fabric':'Ткани','bed':'Матрасы и кровати','bicycle':'Велосипеды','department_store':'Универмаг',
 'trade':'Строительные товары','copyshop':'Копировальный центр','theatre':'Театр','medical_supply':'Медицинские товары',
 'baby_goods':'Детские товары','beverages':'Напитки','doors':'Двери','cinema':'Кинотеатр','tailor':'Ателье',
 'laundry':'Прачечная','pet':'Зоомагазин','confectionery':'Кондитерская','ice_cream':'Мороженое',
}
CUISINES = {'german':'Немецкая','international':'Международная','european':'Европейская',
 'american':'Американская','caucasian':'Кавказская','armenian':'Армянская','uzbek':'Узбекская',
 'turkish':'Турецкая','indian':'Индийская','korean':'Корейская','vietnamese':'Вьетнамская',
 'mexican':'Мексиканская','french':'Французская','mediterranean':'Средиземноморская',
 'fish':'Рыба','steak_house':'Стейки','barbecue':'Блюда на гриле','chicken':'Курица',
 'shawarma':'Шаурма','pasta':'Паста','seafood':'Морепродукты','breakfast':'Завтраки',
 'pancake':'Блины','crepe':'Блины','pie':'Пироги','donut':'Пончики','dessert':'Десерты',
 'ice_cream':'Мороженое','noodle':'Лапша','ramen':'Рамен','vegetarian':'Вегетарианская',
 'vegan':'Веганская','soup':'Супы','local':'Местная','oriental':'Восточная','grill':'Гриль'}
CATEGORY_LABELS = {'shop':'Магазин','amenity':'Заведение','office':'Услуги',
                   'healthcare':'Медицинское учреждение','tourism':'Туристический объект','leisure':'Место отдыха'}

def russian_label(text, translations, fallback):
    value = translations.get(text, text or '')
    return value if value and not any('a' <= c.lower() <= 'z' for c in value) else fallback

def present(place):
    name = (place.get('name') or '').strip()
    street = (place.get('street') or '').strip()
    if not name or 'без названия' in name.lower() or not street or street.startswith('Адрес ') or not any(c.isalpha() for c in street):
        return None
    fallback = CATEGORY_LABELS.get(place.get('category'),'Место')
    kind = russian_label(place.get('kind_label') or place.get('kind'),KINDS,fallback)
    cuisine = ', '.join(dict.fromkeys(russian_label(c.strip(),CUISINES,'') for c in (place.get('cuisine') or '').split(',')))
    cuisine = ', '.join(c for c in cuisine.split(', ') if c) or kind
    ignored = {place.get('kind','').casefold(),place.get('kind_label','').casefold(),
               place.get('cuisine','').casefold(),kind.casefold(),cuisine.casefold()}
    parts = []
    for chunk in (place.get('description') or '').split('. '):
        chunk = chunk.strip().strip('.')
        if chunk and chunk.casefold() not in ignored and chunk not in parts:
            parts.append(chunk)
    return {**place,'name':name,'street':street,'kind_label':kind,'cuisine':cuisine,
            'description':'. '.join(parts),'hours':russian_hours(place.get('hours'))}
