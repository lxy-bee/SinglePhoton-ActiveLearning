# class_mapping.py

CLASS_TO_ID = {
    "apple": 0,
    "banana": 1,
    "building": 2,
    "cap": 3,
    "bike": 4,
    "firehydrant": 5,
    "bin": 6,
    "human": 7,
    "roadblock": 8,
    "ship": 9,
    "waterbottle": 10,
}

ID_TO_CLASS = {
    class_id: class_name
    for class_name, class_id in CLASS_TO_ID.items()
}