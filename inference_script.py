import requests
import json
import time
import csv
from typing import List, Dict, Optional
import os

# Конфигурация
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:0.5b"
OUTPUT_FILE = "inference_report.csv"

def build_payload(prompt: str, model: str = MODEL_NAME, stream: bool = False) -> Dict:
    """
    Формирует тело запроса для Ollama API в формате JSON.

    Эта функция создает словарь, который будет отправлен в POST-запросе
    к эндпоинту /api/generate. Словарь содержит обязательные и опциональные
    параметры для генерации ответа от LLM.

    Args:
        prompt (str): Текстовый промпт (запрос) для языковой модели.
            Обязательный параметр. Не должен быть пустым.
        model (str, optional): Название модели, которую нужно использовать.
            Значение по умолчанию берется из глобальной константы MODEL_NAME.
        stream (bool, optional): Флаг, управляющий потоковой передачей ответа.
            Если True, ответ будет приходить частями (потоком).
            Если False, ответ придет одним JSON-объектом.
            Для данной задачи используется False (значение по умолчанию).

    Returns:
        Dict: Словарь с ключами 'model', 'prompt' и 'stream',
            готовый для сериализации в JSON и отправки на сервер.

    Raises:
        ValueError: Если prompt пустая строка или None.

    Example:
        >>> payload = build_payload("Расскажи о погоде")
        >>> isinstance(payload, dict)
        True
        >>> payload['model']
        'qwen2.5:0.5b'
    """
    if not prompt or not isinstance(prompt, str):
        raise ValueError("Промпт не может быть пустым и должен быть строкой.")
    
    return {
        "model": model,
        "prompt": prompt,
        "stream": stream
    }

def send_request_to_ollama(prompt: str) -> Optional[str]:
    """
    Отправляет POST-запрос к Ollama серверу и возвращает сгенерированный ответ.

    Функция создает полезную нагрузку с помощью build_payload(), отправляет
    HTTP POST-запрос на URL, указанный в конфигурации, обрабатывает ответ
    сервера и извлекает из него текст, сгенерированный LLM.

    Процесс работы функции:
    1. Вызывает build_payload() для подготовки данных.
    2. Устанавливает HTTP-заголовок 'Content-Type: application/json'.
    3. Отправляет POST-запрос с таймаутом 60 секунд.
    4. Проверяет статус-код ответа. Если не 200, выбрасывает исключение.
    5. Декодирует JSON из тела ответа.
    6. Извлекает значение поля 'response' из декодированных данных.
    7. Логирует промпт и длину ответа в консоль.
    8. Возвращает строку ответа без лишних пробелов по краям.

    Args:
        prompt (str): Текстовый промпт для отправки модели.

    Returns:
        Optional[str]: Строка с ответом модели, очищенная от лишних пробелов.
            Возвращает None, если произошла ошибка на любом этапе выполнения
            (ошибка сети, парсинга JSON, валидации промпта).

    Raises:
        Никакие исключения не вылетают наружу из этой функции, так как
        все ошибки обрабатываются внутри, и в случае сбоя возвращается None.

    Example:
        >>> response = send_request_to_ollama("2+2=?")
        >>> isinstance(response, str)
        True
        >>> len(response) > 0
        True
    """
    payload = build_payload(prompt)
    headers = {"Content-Type": "application/json"}
    
    try:
        print(f"  [*] Отправка запроса: '{prompt[:60]}{'...' if len(prompt)>60 else ''}'")
        response = requests.post(
            OLLAMA_URL, 
            headers=headers, 
            json=payload, 
            timeout=60  # 60 секунд на ожидание ответа, чтобы не зависнуть навсегда
        )
        response.raise_for_status()  # Автоматически поднимет исключение для статусов 4xx и 5xx
        
        response_data = response.json()
        answer = response_data.get("response", "")
        cleaned_answer = answer.strip()
        
        print(f"  [+] Получен ответ длиной {len(cleaned_answer)} символов.")
        return cleaned_answer
        
    except requests.exceptions.RequestException as req_err:
        print(f"  [X] Сетевая ошибка при запросе к Ollama: {req_err}")
        return None
    except json.JSONDecodeError as json_err:
        print(f"  [X] Ошибка парсинга JSON ответа: {json_err}")
        return None
    except Exception as e:
        print(f"  [X] Непредвиденная ошибка: {e}")
        return None

def run_inference_session(prompts: List[str]) -> List[Dict[str, str]]:
    """
    Проводит сессию инференса, обрабатывая список промптов и собирая ответы.

    Функция итерируется по предоставленному списку текстовых запросов.
    Для каждого промпта она:
    1. Вызывает функцию send_request_to_ollama().
    2. Делает паузу в 0.5 секунды для снижения нагрузки на сервер LLM.
    3. Сохраняет пару 'запрос-ответ' в виде словаря.
    4. Собирает все словари в итоговый список.

    Args:
        prompts (List[str]): Список строк, каждая из которых является
            отдельным запросом к языковой модели.

    Returns:
        List[Dict[str, str]]: Список словарей, где каждый словарь имеет
            формат {'prompt': str, 'response': str}.
            Если для какого-то промпта ответ получить не удалось,
            в поле 'response' будет записана строка 'ERROR: ответ не получен'.

    Raises:
        TypeError: Если входной аргумент prompts не является списком.

    Example:
        >>> test_prompts = ["Скажи 'Привет'", "Скажи 'Пока'"]
        >>> results = run_inference_session(test_prompts)
        >>> len(results) == 2
        True
        >>> 'prompt' in results[0] and 'response' in results[0]
        True
    """
    if not isinstance(prompts, list):
        raise TypeError("Аргумент 'prompts' должен быть списком строк.")
    
    results: List[Dict[str, str]] = []
    
    total = len(prompts)
    for idx, prompt in enumerate(prompts, 1):
        print(f"\n--- Обработка запроса {idx}/{total} ---")
        answer = send_request_to_ollama(prompt)
        
        results.append({
            "prompt": prompt,
            "response": answer if answer is not None else "ERROR: ответ не получен"
        })
        time.sleep(0.5)  # Небольшая вежливая задержка
        
    print("\n=== Сессия инференса завершена. ===")
    return results

def save_results_to_csv(results: List[Dict[str, str]], filepath: str = OUTPUT_FILE) -> None:
    """
    Сохраняет результаты инференса в CSV-файл с указанными столбцами.

    Функция создает (или перезаписывает) файл в формате CSV на диске.
    Она добавляет заголовки столбцов 'Запрос к LLM' и 'Вывод LLM',
    а затем построчно записывает все результаты из списка словарей.
    Разделителем полей установлен символ ';' (точка с запятой).
    Кодировка файла - 'utf-8-sig', что обеспечивает совместимость с MS Excel
    на Windows (BOM позволяет корректно отображать кириллицу).

    В процессе работы функция логирует путь сохранения файла и общее
    количество записанных строк данных.

    Args:
        results (List[Dict[str, str]]): Список результатов инференса.
            Каждый элемент должен содержать ключи 'prompt' и 'response'.
        filepath (str, optional): Абсолютный или относительный путь к
            выходному CSV-файлу. Значение по умолчанию берется из
            константы OUTPUT_FILE ('inference_report.csv' в текущей папке).

    Returns:
        None

    Raises:
        IOError: Если файл не может быть создан или записан (например,
            папка не существует или недостаточно прав).
        KeyError: Если в словарях результатов отсутствуют нужные ключи.

    Example:
        >>> dummy_results = [{'prompt': 'Тест', 'response': 'Ответ'}]
        >>> save_results_to_csv(dummy_results, 'test.csv')
        Результаты успешно сохранены в файл: test.csv
        Всего записей: 1
    """
    try:
        with open(filepath, 'w', newline='', encoding='utf-8-sig') as csvfile:
            # Определяем названия столбцов на русском, как требует задание
            fieldnames = ['Запрос к LLM', 'Вывод LLM']
            # Ключевое изменение: параметр delimiter=';'
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, delimiter=';')
            
            # Запись заголовков
            writer.writeheader()
            
            # Запись строк данных
            for row in results:
                writer.writerow({
                    'Запрос к LLM': row['prompt'],
                    'Вывод LLM': row['response']
                })
                
        abs_path = os.path.abspath(filepath)
        print(f"\nРезультаты успешно сохранены в файл: {abs_path}")
        print(f"Всего записей: {len(results)}")
        
    except IOError as e:
        print(f"[X] Ошибка ввода-вывода при сохранении CSV: {e}")
        raise
    except KeyError as e:
        print(f"[X] Ошибка структуры данных результатов: {e}")
        raise

def main():
    """
    Точка входа в программу. Определяет список из 10 запросов, запускает
    инференс, сохраняет отчет и выводит результаты в консоль.

    Функция выполняет следующие шаги:
    1. Определяет список `test_prompts`, содержащий ровно 10 разнообразных
       произвольных запросов для тестирования LLM.
    2. Вызывает `run_inference_session()`, передавая ему этот список.
    3. Получает список словарей с результатами.
    4. Передает результаты в `save_results_to_csv()` для формирования
       CSV-отчета.
    5. Выводит форматированную таблицу с результатами в консоль для
       предварительного просмотра.

    Прямой вызов функции `main()` происходит только в случае, если скрипт
    запущен напрямую, а не импортирован как модуль.
    """
    # 10 произвольных запросов, охватывающих разные темы
    test_prompts = [
        "Объясни, что такое машинное обучение простыми словами.",
        "Напиши рецепт классического яблочного пирога.",
        "Перечисли 5 самых высоких гор в мире.",
        "Что означает фразеологизм 'спустя рукава'? Приведи пример.",
        "Напиши короткую сказку на ночь про робота-садовника.",
        "Как установить Python библиотеку с помощью pip?",
        "Сгенерируй три креативных названия для магазина свечей.",
        "Объясни разницу между SSD и HDD накопителями.",
        "Напиши хокку про осень.",
        "Каковы основные принципы тайм-менеджмента?"
    ]
    
    print("="*50)
    print("ЗАПУСК СЕССИИ ИНФЕРЕНСА")
    print(f"Модель: {MODEL_NAME}")
    print(f"Количество запросов: {len(test_prompts)}")
    print("="*50)
    
    # Запуск инференса
    inference_results = run_inference_session(test_prompts)
    
    # Сохранение в CSV отчет
    save_results_to_csv(inference_results)
    
    # Вывод итоговой таблицы на экран
    print("\n" + "="*50)
    print("ИТОГОВЫЙ ОТЧЕТ ИНФЕРЕНСА")
    print("="*50)
    for i, entry in enumerate(inference_results, 1):
        print(f"\n--- Запрос {i} ---")
        print(f"[Запрос]: {entry['prompt']}")
        # Обрезаем слишком длинные ответы для читаемости в консоли
        response_preview = entry['response']
        if len(response_preview) > 200:
            response_preview = response_preview[:200] + "..."
        print(f"[Ответ] : {response_preview}")

if __name__ == "__main__":
    main()