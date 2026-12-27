import argparse
import csv
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "itmo-hdu-flat-price-prediction-2026-2027"
ERROR_BOUND = 250_000  # Гипотеза о границе шума в обучающих ценах, руб.
FEATURES = (
    "intercept", "gas", "hot_water", "central_heating", "kitchen_area > 10",
    "bath_area > 15", "year < 1940", "ceil_height > 3", "floor_max >= 10",
    "first_floor", "last_floor", "extra_area_count = 1", "extra_area_count = 2",
    "rooms = 1", "rooms = 2", "rooms = 3", "rooms >= 4",
)
P = len(FEATURES)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def features(r):
    rooms, floor = int(r["rooms_count"]), int(r["floor"])
    top, extra = int(r["floor_max"]), int(r["extra_area_count"])
    flags = (
        True, r["gas"] == "Yes", r["hot_water"] == "Yes",
        r["central_heating"] == "Yes", float(r["kitchen_area"]) > 10,
        float(r["bath_area"]) > 15, int(r["year"]) < 1940,
        float(r["ceil_height"]) > 3, top >= 10, floor == 1, floor == top,
        extra == 1, extra == 2, rooms == 1, rooms == 2, rooms == 3, rooms >= 4,
    )
    # Храним только индексы единиц в двоичном векторе признаков.
    active = tuple(i for i, flag in enumerate(flags) if flag)
    return r["district_name"], float(r["total_area"]), active


class Model(NamedTuple):
    district: dict
    weights: list
    scale: float = 1.0

    def predict(self, district, area, active):
        return area * self.district[district] * sum(self.weights[i] for i in active) * self.scale


def zeros():
    return [[0.0] * P for _ in range(P)]


def statistics_by_district(rows):
    """Для каждого района накапливаем G = XᵀX и h = Xᵀy, строка X равна S·x."""
    grams = defaultdict(zeros)
    rhs = defaultdict(lambda: [0.0] * P)
    for d, area, active, price in rows:
        g, h = grams[d], rhs[d]
        square, product = area * area, area * price
        for i in active:
            h[i] += product
            for j in active:
                g[i][j] += square
    return grams, rhs


def least_squares(grams, rhs, district):
    """Решаем нормальные уравнения для общих коэффициентов методом Холецкого."""
    a, b = zeros(), [0.0] * P
    for d, factor in district.items():
        for i in range(P):
            b[i] += factor * rhs[d][i]
            for j in range(i + 1):
                a[i][j] += factor ** 2 * grams[d][i][j]

    # A = L Lᵀ, затем L z = b и Lᵀ beta = z.
    lower, z, beta = zeros(), [0.0] * P, [0.0] * P
    for i in range(P):
        for j in range(i + 1):
            t = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if t <= 0:
                    raise ValueError("Признаки линейно зависимы или данных недостаточно")
                lower[i][i] = math.sqrt(t)
            else:
                lower[i][j] = t / lower[j][j]
        z[i] = (b[i] - sum(lower[i][j] * z[j] for j in range(i))) / lower[i][i]
    for i in reversed(range(P)):
        tail = sum(lower[j][i] * beta[j] for j in range(i + 1, P))
        beta[i] = (z[i] - tail) / lower[i][i]
    return beta


def fit_als(grams, rhs):
    """Чередуем МНК для общих весов и одномерный МНК для каждого района."""
    factors = dict.fromkeys(sorted(grams), 1.0)
    for _ in range(100):
        beta = least_squares(grams, rhs, factors)
        updated = {}
        for d in factors:
            gb = [math.sumprod(row, beta) for row in grams[d]]
            updated[d] = math.sumprod(beta, rhs[d]) / math.sumprod(beta, gb)
        # Масштабы двух множителей по отдельности не идентифицируются.
        minimum = min(updated.values())
        updated = {d: v / minimum for d, v in updated.items()}
        change = max(abs(updated[d] - factors[d]) for d in factors)
        factors = updated
        if change < 1e-10:
            return Model(factors, least_squares(grams, rhs, factors))
    raise RuntimeError("Чередующийся МНК не сошёлся")


def integer_ratios(values, reference):
    """Ищем наименьший масштаб, при котором все отношения близки к целым."""
    for n in range(1, 1001):
        scaled = [n * value / reference for value in values]
        rounded = [round(v) for v in scaled]
        if max(abs(v - k) for v, k in zip(scaled, rounded)) < 0.1:
            return rounded
    raise ValueError("Для этих оценок не найдены простые целочисленные отношения")


def fit_scale(rows, base):
    """Пересекаем интервалы из |y - c·f| ≤ ERROR_BOUND и выбираем простую дробь."""
    low, high = 0.0, math.inf
    for d, area, active, price in rows:
        f = base.predict(d, area, active)
        if f <= 0:
            raise ValueError("Неположительный базовый прогноз")
        low = max(low, (price - ERROR_BOUND) / f)
        high = min(high, (price + ERROR_BOUND) / f)
        if low > high:
            raise ValueError("Модель несовместима с принятой границей шума")
    for denominator in range(1, 1001):
        numerator = math.ceil(low * denominator)
        if numerator / denominator <= high:
            return Fraction(numerator, denominator), low, high
    raise ValueError("В допустимом интервале не найден простой масштаб")


def fit(rows, verbose=False):
    grams, rhs = statistics_by_district(rows)
    raw = fit_als(grams, rhs)
    ratios = integer_ratios(raw.district.values(), min(raw.district.values()))
    district = dict(zip(raw.district, ratios))
    beta = least_squares(grams, rhs, district)
    weights = integer_ratios(beta, beta[0])
    scale, low, high = fit_scale(rows, Model(district, weights))
    if verbose:
        print("Район                     МНК      Целый множитель")
        for d in district:
            print(f"{d:20} {raw.district[d]:12.7f} {district[d]:6d}")
        print("Признак                МНК после округления районов   Вес")
        for name, value, weight in zip(FEATURES, beta, weights):
            print(f"{name:24} {value:18.6f} {weight:10d}")
        print(f"Масштаб от {low:.10f} до {high:.10f}, выбран {scale}")
    return raw, Model(district, weights, float(scale))


def rmse(model, rows):
    return math.sqrt(math.fsum(
        (model.predict(d, area, active) - price) ** 2
        for d, area, active, price in rows
    ) / len(rows))


def submit(test_path, output_path, model):
    ids = set()
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("index", "price"))
        for r in read_rows(test_path):
            idx = r["index"]
            if idx in ids:
                raise ValueError(f"Duplicate index: {idx}")
            ids.add(idx)
            value = model.predict(*features(r))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid prediction: {idx}")
            writer.writerow((idx, math.floor(value + 0.5)))
    if not ids:
        raise ValueError("Empty test data")
    print(f"Записано прогнозов — {len(ids)}. Файл — {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    p.add_argument("--validate", action="store_true", help="Проверить разбиение 80/20 и показать коэффициенты")
    args = p.parse_args()
    train, test = args.data_dir / "data.csv", args.data_dir / "test.csv"
    if args.output.resolve() in (train.resolve(), test.resolve()):
        p.error("Укажите выходной файл, отличный от исходных данных")
    rows = [(*features(r), float(r["price"])) for r in read_rows(train)]
    if args.validate:
        split = len(rows) // 5
        raw, fitted = fit(rows[split:])
        print(f"Обучение на {len(rows)-split} строках, проверка на первых {split}")
        print(f"RMSE до округления цены, МНК — {rmse(raw, rows[:split]):.6f}")
        print(f"RMSE до округления цены, итоговая модель — {rmse(fitted, rows[:split]):.6f}")

    print(f"Итоговое обучение на {len(rows)} строках")
    _, model = fit(rows, verbose=args.validate)
    submit(test, args.output, model)


if __name__ == "__main__":
    main()
