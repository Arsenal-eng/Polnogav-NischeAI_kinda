# EIGEN

Экспериментальный проект по созданию собственной интеллектуальной системы на базе открытой языковой модели.

## Текущая стадия

**Фаза 01: веб-интерфейс.** Сейчас сайт работает как frontend-демо: можно открыть интерфейс, начать новый диалог и отправлять тестовые сообщения. Ответы пока не генерируются языковой моделью.

## Стек

- HTML — структура интерфейса
- CSS — оформление и адаптивная вёрстка
- JavaScript — поведение интерфейса
- Python — будущий движок, интеграция модели и эксперименты

## Публикация через GitHub Pages

1. Открой Settings репозитория.
2. Перейди в Pages.
3. В разделе Build and deployment выбери **Deploy from a branch**.
4. Выбери ветку `main` и папку `/(root)`, затем Save.
5. Через минуту сайт будет доступен по адресу GitHub Pages.

## План разработки

1. [x] Первый интерфейс.
2. [ ] Подключить Python API.
3. [ ] Выбрать компактную открытую языковую модель с подходящей лицензией.
4. [ ] Реализовать обмен сообщениями между сайтом и моделью.
5. [ ] Добавить отдельную систему памяти и тестовый стенд.

**Важно:** интерфейс и языковая модель — разные части проекта. Наличие сайта ещё не означает, что ИИ уже подключён.


## First Python experiment

Open the [EIGEN_01 Colab notebook](https://colab.research.google.com/github/Arsenal-eng/Polnogav-NischeAI_kinda/blob/main/notebooks/EIGEN_01.ipynb) to load **Qwen3-0.6B** and test a multi-turn chat.

The notebook is designed for Google Colab. Select a GPU runtime if one is available. The model is distributed under the Apache 2.0 license and supports multilingual chat. This is inference with an existing model, not training EIGEN's own weights.

Model card: https://huggingface.co/Qwen/Qwen3-0.6B
