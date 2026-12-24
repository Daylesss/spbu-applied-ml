# Куда направить обращение читателя

Модель распределяла обращения между четырьмя отделами библиотеки. Вопрос о том, в каком филиале стоит книга, относится к каталогу, а просьба продлить её — к абонементу. Все варианты верно разобрали 36 обращений, поэтому интереснее сравнить время и расход токенов. Тексты и метки подготовил ИИ-ассистент до эксперимента. Человек их пока не проверял. [Бенчмарк](benchmark.csv) · [Правила разметки](annotation.md)

## Что дало наибольшую экономию

Просьба вернуть только ID и код отдела сократила ответы Sol сильнее, чем перевод инструкции на английский. Быстрее всего Sol справилась с одним пакетом из 36 обращений, поскольку служебный контекст передавался один раз. При одинаковой инструкции и трёх пакетах по 12 у Astra ушло в 4,6 раза больше расчётных кредитов. [Метрики](metrics.csv) · [Ставки для расчёта кредитов](https://help.openai.com/en/articles/12642688-chatgpt-rate-card-for-plus-pro-and-business)

![Выходные токены, время и расчётные кредиты для пяти способов разметить те же 36 обращений](variants.svg)

Вставка текста Ponytail в промпт сэкономила один выходной токен. При вызове Ponytail как навыка Codex ответы сократились с 430 до 387 токенов, хотя ввод вырос. GEPA на отдельных примерах сократила саму инструкцию с 275 до 207 байт. Длина ответов на тесте осталась прежней, и за один прогон настройка не окупилась. [Версия Ponytail](https://github.com/DietrichGebert/ponytail/blob/c01848810e995f356b91dfcf5d1d24fa8c5dda67/skills/ponytail/SKILL.md) · [Настройка GEPA](runs/tuning/selection.json)

## Днём и ночью

В 13:30 и в 04:30 по Нью-Йорку Sol дважды разметила те же обращения. Самый быстрый прогон пришёлся на ночь, но второй ночной занял больше времени, чем один из дневных. Ночью общее число токенов по медиане снизилось всего на 0,5%, а счётчик недельной квоты во всех четырёх случаях остался на 15%. Этих замеров мало, чтобы выбрать более выгодное время. [Замеры по времени суток](timing.md)

![Время каждого из четырёх прогонов по двум повторам днём и ночью в США](timing.svg)

## Запуск

Отчёт и графики можно собрать из [сохранённых журналов](runs).

```bash
cd hw4
pip install -r requirements.txt
python report.py
python plot.py
```

<details>
<summary>Повторить эксперименты на подписке Codex</summary>

Использованы Python 3.12 и Codex CLI 0.177.4 с авторизацией ChatGPT. Новые запросы расходуют квоту подписки.

```bash
python experiment.py compare runs/repeat
python tune.py
python experiment.py gepa runs/gepa-repeat --prompt tuned_prompt_new.txt
curl -fsSL https://raw.githubusercontent.com/DietrichGebert/ponytail/c01848810e995f356b91dfcf5d1d24fa8c5dda67/skills/ponytail/SKILL.md -o /tmp/spbu-ml-ponytail.md
python experiment.py ponytail runs/ponytail-repeat --skill /tmp/spbu-ml-ponytail.md
python experiment.py native runs/native-repeat --skill /tmp/spbu-ml-ponytail.md
python report.py
```

Чтобы повторить сравнение по времени суток, запустите `python experiment.py timing runs/day-repeat` в 13:30 по Нью-Йорку. Для 04:30 и каждого следующего повтора укажите новую папку.

</details>
