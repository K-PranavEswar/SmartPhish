from urllib.parse import urlparse
from ipaddress import ip_address
import re
import math

SPECIAL_CHARS = set("@!$%^*+~'()[]{};,\\|<>\"`")

def extract_url_features(url):
    url = url.strip()

    if not url:
        raise ValueError("URL cannot be empty.")

    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)

    if parsed.scheme.lower() not in ["http", "https"]:
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    host = parsed.hostname

    if not host:
        raise ValueError("Invalid URL. Domain name is missing.")

    host = host.lower()
    full_url = url

    try:
        ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    host_parts = host.split(".")
    tld = host_parts[-1] if len(host_parts) > 1 else ""

    domain_length = len(host)
    url_length = len(full_url)

    letters = sum(char.isalpha() for char in full_url)
    digits = sum(char.isdigit() for char in full_url)

    special_count = sum(
        char in SPECIAL_CHARS for char in full_url
    )

    encoded_count = len(
        re.findall(r"%[0-9a-fA-F]{2}", full_url)
    )

    subdomain_count = max(len(host_parts) - 2, 0)

    query = parsed.query
    path = parsed.path

    features = {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_ip,
        "TLD": tld,
        "TLDLength": len(tld),
        "NoOfSubDomain": subdomain_count,
        "HasObfuscation": int(encoded_count > 0),
        "NoOfObfuscatedChar": encoded_count,
        "ObfuscationRatio": encoded_count / max(url_length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(url_length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(url_length, 1),
        "NoOfEqualsInURL": full_url.count("="),
        "NoOfQMarkInURL": full_url.count("?"),
        "NoOfAmpersandInURL": full_url.count("&"),
        "NoOfOtherSpecialCharsInURL": special_count,
        "SpacialCharRatioInURL": special_count / max(url_length, 1),
        "IsHTTPS": int(parsed.scheme.lower() == "https")
    }

    return features
