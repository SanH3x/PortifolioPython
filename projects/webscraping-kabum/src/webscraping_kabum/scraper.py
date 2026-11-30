"""Coleta de produtos da Kabum usando Selenium."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


DEFAULT_URL = (
    "https://www.kabum.com.br/hardware/placa-de-video-vga?page_number=1&page_size=90&facet_filters=&sort=most_searched"
)

PRODUCT_LINK_SELECTOR = "a[href*='/produto']"
PRICE_SELECTOR = "span"
PRICE_PATTERN = re.compile(r"R\$\s*[\d.]+(?:,\d{2})?", re.IGNORECASE)


def normalize_text(value: str) -> str:
    """Normaliza espaços comuns e espaços não separáveis."""
    return " ".join(value.replace("\xa0", " ").split())


def is_price_text(value: str) -> bool:
    """Verifica se o texto contém um preço em reais."""
    return bool(PRICE_PATTERN.search(normalize_text(value)))


def extract_price_text(value: str) -> str | None:
    """Extrai o primeiro preço encontrado no texto."""
    normalized = normalize_text(value)
    match = PRICE_PATTERN.search(normalized)

    if not match:
        return None

    return match.group(0)


def is_discounted_price(element) -> bool:
    """
    Identifica preço antigo/promocional.

    A Kabum utiliza a classe:
    text-xs text-gray-400 line-through h-16 text-left
    """
    class_name = element.get_attribute("class") or ""

    return (
        "line-through" in class_name
        or "line-through" in class_name.lower()
    )


def get_price_elements(container) -> list:
    """Obtém elementos de preço dentro de um card específico."""
    elements = container.find_elements(By.CSS_SELECTOR, PRICE_SELECTOR)

    return [
        element
        for element in elements
        if is_price_text(element.text)
    ]


def select_product_price(price_elements: list) -> str | None:
    """
    Seleciona o preço atual do produto.

    Regras:
    - Em promoção, ignora o preço riscado e usa o preço atual.
    - Sem promoção, usa o único preço disponível.
    - Se houver mais de um preço não riscado, usa o primeiro encontrado.
    """
    if not price_elements:
        return None

    regular_prices = [
        element
        for element in price_elements
        if not is_discounted_price(element)
    ]

    selected_elements = regular_prices or price_elements

    for element in selected_elements:
        price = extract_price_text(element.text)

        if price:
            return price

    return None


def clean_product_name(value: str) -> str:
    """Remove preços e textos auxiliares do nome do produto."""
    value = normalize_text(value)

    # Remove preços como:
    # R$ 1.882,34
    value = PRICE_PATTERN.sub("", value)

    # Remove alguns textos que podem aparecer junto ao nome.
    ignored_fragments = (
        "à vista",
        "a vista",
        "no pix",
        "via pix",
        "boleto",
        "cartão",
        "cartao",
        "parcelado",
        "parcela",
        "comprar",
        "ver detalhes",
        "adicionar ao carrinho",
    )

    lines = []

    for line in value.splitlines():
        line = normalize_text(line)

        if not line:
            continue

        normalized_line = line.lower()

        if any(fragment in normalized_line for fragment in ignored_fragments):
            continue

        if is_price_text(line):
            continue

        lines.append(line)

    return normalize_text(" ".join(lines))


PRODUCT_NAME_SELECTOR = (
    "span.text-sm.text-left.text-gray-800.text-ellipsis."
    "line-clamp-2.break-normal.h-40"
)


def extract_product_name(link, container) -> str | None:
    """
    Extrai o nome da GPU usando o span específico do card da Kabum.
    """

    # Seletor principal informado pela estrutura atual da página.
    name_elements = container.find_elements(
        By.CSS_SELECTOR,
        PRODUCT_NAME_SELECTOR,
    )

    for element in name_elements:
        name = normalize_text(element.text)

        if name:
            return name

    # Fallback: procura pelo conjunto parcial de classes,
    # caso alguma classe visual seja alterada.
    fallback_elements = container.find_elements(
        By.CSS_SELECTOR,
        "span.text-sm.text-left.text-gray-800",
    )

    for element in fallback_elements:
        name = normalize_text(element.text)

        if name and not is_price_text(name):
            return name

    # Último fallback: texto do próprio link.
    link_name = normalize_text(link.text)

    if link_name and not is_price_text(link_name):
        return link_name

    return None


def find_product_container(link):
    """
    Localiza o menor elemento-pai que contém o preço do produto.

    Isso evita buscar o preço em um container maior que englobe
    vários produtos da página.
    """
    container = link

    for _ in range(8):
        price_elements = get_price_elements(container)

        if price_elements:
            return container

        try:
            container = container.find_element(By.XPATH, "..")
        except NoSuchElementException:
            break

    return None


def extract_product(link) -> dict[str, str] | None:
    """Extrai nome e preço de um único produto."""
    container = find_product_container(link)

    if container is None:
        return None

    price_elements = get_price_elements(container)
    price = select_product_price(price_elements)

    if not price:
        return None

    name = extract_product_name(link, container)

    if not name:
        return None

    return {
        "Produto": name,
        "Preço": price,
    }


def collect_products(
    url: str = DEFAULT_URL,
    timeout: int = 60,
    headed: bool = False,
    debug_html: Path | None = None,
) -> pd.DataFrame:
    """Abre a página e coleta nome e preço de cada produto."""
    options = Options()

    if not headed:
        options.add_argument("--headless=new")

    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-blink-features=AutomationControlled")

    driver = webdriver.Chrome(options=options)

    try:
        driver.get(url)

        def product_links_available(browser):
            links = browser.find_elements(
                By.CSS_SELECTOR,
                PRODUCT_LINK_SELECTOR,
            )

            return links if links else False

        try:
            links = WebDriverWait(driver, timeout).until(
                product_links_available
            )
        except TimeoutException as error:
            if debug_html:
                debug_html.parent.mkdir(parents=True, exist_ok=True)
                debug_html.write_text(
                    driver.page_source,
                    encoding="utf-8",
                )

            raise TimeoutException(
                "Nenhum link de produto foi encontrado. "
                f"Verifique o HTML salvo em: {debug_html}"
            ) from error

        products: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        for link in links:
            product_url = link.get_attribute("href") or ""

            if product_url in seen_urls:
                continue

            product = extract_product(link)

            if product is None:
                continue

            products.append(product)
            seen_urls.add(product_url)

        if not products:
            if debug_html:
                debug_html.parent.mkdir(parents=True, exist_ok=True)
                debug_html.write_text(
                    driver.page_source,
                    encoding="utf-8",
                )

            raise RuntimeError(
                "Os links de produtos foram encontrados, "
                "mas nenhum preço válido pôde ser extraído."
            )

        return pd.DataFrame(
            products,
            columns=["Produto", "Preço"],
        )

    finally:
        driver.quit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Coleta preços de placas de vídeo da Kabum."
    )

    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help="URL da listagem de produtos.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "projects/webscraping-kabum/data/precos_kabum.csv"
        ),
        help="Arquivo CSV de saída.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Tempo máximo de espera pelos produtos.",
    )

    parser.add_argument(
        "--headed",
        action="store_true",
        help="Executa o Chrome visivelmente.",
    )

    parser.add_argument(
        "--debug-html",
        type=Path,
        default=Path(
            "projects/webscraping-kabum/results/kabum_debug.html"
        ),
        help="Arquivo HTML para diagnóstico em caso de erro.",
    )

    args = parser.parse_args()

    data = collect_products(
        url=args.url,
        timeout=args.timeout,
        headed=args.headed,
        debug_html=args.debug_html,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(
        args.output,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"{len(data)} produtos salvos em:")
    print(args.output)


if __name__ == "__main__":
    main()
