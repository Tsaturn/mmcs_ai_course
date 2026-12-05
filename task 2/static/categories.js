'use strict';
// Presentation groups only: preserve the original OSM category and kind fields.
const PLACE_CATEGORIES = [
 ['food','Еда','#ff9e59','M8 3v7m-3-7v5a3 3 0 0 0 6 0V3M8 11v10M18 3c-3 3-3 8 0 9v9m0-18v9'],
 ['groceries','Продукты','#5ca5f1','m4 10 2 10h12l2-10ZM8 10l3-7m5 7-3-7M9 14v3m6-3v3M3 10h18'],
 ['medicine','Медицина','#f482b1','M9 3h6v6h6v6h-6v6H9v-6H3V9h6Z'],
 ['shops','Магазины','#5ca5f1','M3 3h3l3 12h10l2-8H7M9 19h.01M18 19h.01'],
 ['auto','Авто','#9981f6','m5 10 2-6h10l2 6M4 10h16v8H4ZM7 18v3m10-3v3M7 14h1m8 0h1'],
 ['beauty','Красота','#f482b1','m8 10 9-7M8 14l9 7M15 5l-4 7 4 7M6 8a3 3 0 1 0 0 6 3 3 0 0 0 0-6Zm0 6a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z'],
 ['building','Стройка и ремонт','#5ca5f1','M4 7l4-4h7v4h-5l-2 2Zm7 0v14h4V7m0-4h4v6h-4'],
 ['government','Государство','#a7aaae','M5 22V2m1 2h13v9H6'],
 ['post','Почта','#a7aaae','M3 7l9-5 9 5v14H3Zm0 1 9 7 9-7M3 21l7-7m11 7-7-7'],
 ['finance','Банки и финансы','#9981f6','m2 8 10-6 10 6ZM5 10v9m7-9v9m7-9v9M3 22h18M10 12h4m-4 4h4'],
 ['services','Услуги','#9981f6','M8 6V3h8v3M3 7h18v14H3Zm0 5 9 4 9-4m-9 2v4'],
 ['transport','Транспорт','#3e79cd','M5 3h14v16H5Zm0 4h14M5 14h14M7 17h.01M17 17h.01M7 19v3m10-3v3'],
 ['leisure','Развлечения и отдых','#ce82db','M12 2v20M2 12h20M5 5l14 14M5 19 19 5M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16Z'],
 ['tourism','Туризм','#9981f6','M12 21V6m0 0C8 1 4 3 3 7l9-1c4-5 8-2 9 2l-9-2m0 0C7 6 5 10 5 13l7-7c5 1 7 5 7 8Z'],
 ['education','Образование','#a7aaae','m2 8 10-5 10 5-10 5Zm4 3v7c4 3 8 3 12 0v-7m4-3v10'],
 ['sport','Спорт','#64ae09','M7 3h10v7a5 5 0 0 1-10 0Zm0 2H3v4c0 3 2 4 5 4m9-8h4v4c0 3-2 4-5 4M12 15v6m-4 0h8'],
 ['pets','Домашние животные','#5ca5f1','M8 13c-5 6-1 9 4 6 5 3 9 0 4-6-2-3-6-3-8 0ZM5 6v3m5-7v4m5-4v4m4 0v3'],
 ['other','Прочее','#5ca5f1','M5 12h.01M12 12h.01M19 12h.01']
].map(([id,label,color,icon])=>({id,label,color,icon}));

const CATEGORY_KINDS = {
 food:'cafe restaurant fast_food bar pub ice_cream food_court',
 groceries:'supermarket convenience bakery butcher greengrocer seafood confectionery alcohol beverages coffee tea dairy cheese deli frozen_food pasta spices health_food farm food',
 medicine:'pharmacy hospital clinic doctors dentist optician medical_supply',
 auto:'car car_repair car_parts car_wash car_rental fuel tyres motorcycle motorcycle_repair motorcycle_parts',
 beauty:'beauty hairdresser cosmetics massage tattoo hairdresser_supply perfumery',
 building:'hardware doityourself power_tools tiles doors windows building_materials paint flooring trade bathroom_furnishing plumbing glaziery',
 government:'townhall courthouse police fire_station government embassy public_building',
 post:'post_office post_box parcel_locker outpost logistics',
 finance:'bank atm insurance money_lender money_transfer bureau_de_change pawnbroker financial',
 services:'company lawyer estate_agent it coworking dry_cleaning laundry tailor copyshop repair shoe_repair locksmith funeral_directors employment_agency notary accountant',
 transport:'bus_station bus_stop railway_station train_station taxi ferry_terminal bicycle_rental ticket travel_agent',
 leisure:'park playground cinema theatre nightclub library museum gallery arts_centre amusement_arcade theme_park zoo aquarium bookmaker gambling',
 tourism:'hotel hostel guest_house apartment motel campsite camp_site caravan_site attraction viewpoint information travel_agency',
 education:'school kindergarten university college driving_school language_school music_school training',
 sport:'fitness_centre sports_centre swimming_pool stadium sports outdoor bicycle pitch ice_rink dance yoga',
 pets:'pet veterinary pet_grooming animal_boarding animal_shelter'
};
const KIND_GROUP = new Map(Object.entries(CATEGORY_KINDS).flatMap(([group,kinds])=>kinds.split(' ').map(kind=>[kind,group])));
function placeCategory(place){
 if(KIND_GROUP.has(place.kind))return KIND_GROUP.get(place.kind);
 if(place.category==='healthcare')return 'medicine';
 if(place.category==='tourism')return 'tourism';
 if(place.category==='office')return 'services';
 if(place.category==='leisure')return 'leisure';
 if(place.category==='shop')return 'shops';
 return 'other';
}
