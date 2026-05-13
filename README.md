# cyberphys_lab2
Вариант на 3

## Установка
1) Установить ollama из официального источника
```
В моем случае(для windows 10) это файл установки OllamaSetup.exe с сайта весом 2 ГБ
```
2) Загрузить модель Qwen2.5:0.5B
```
ollama pull qwen2.5:0.5b
```
3) Проверить работу сервера
```
curl http://localhost:11434/api/tags
```
4) Установить зависимости python(requests, остальное встроенные библиотеки)
```
python3 -m pip3 install -r requirements.txt
```
5) Запустить скрипт
```
python3 inference.py
```

## Результат
CSV-file с результатами инференса.
