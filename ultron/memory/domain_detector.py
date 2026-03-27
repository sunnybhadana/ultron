"""Domain detector — classifies queries into knowledge domains.

Single Responsibility: Detects which domain a query belongs to.
This enables domain-specific memory retrieval and pattern application.
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


# Domain keywords — extend this to support more domains
_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "java": [
        "java", "jvm", "jdk", "javac", "jar", "maven", "gradle",
        "public static void", "system.out", "extends", "implements",
        "abstract class", "interface", "package", "import java",
        "arraylist", "hashmap", "string[]", "throws", "try catch",
    ],
    "spring-boot": [
        "spring", "springboot", "spring boot", "spring-boot",
        "@autowired", "@component", "@service", "@repository",
        "@controller", "@restcontroller", "@requestmapping",
        "@getmapping", "@postmapping", "application.properties",
        "application.yml", "thymeleaf", "@bean", "@configuration",
        "spring data", "spring security", "spring mvc",
    ],
    "python": [
        "python", "pip", "venv", "virtualenv", "conda",
        "def ", "class ", "import ", "from ", "__init__",
        "self.", "pytest", "django", "flask", "fastapi",
        "pandas", "numpy", "list comprehension", "decorator",
    ],
    "javascript": [
        "javascript", "js", "node", "npm", "yarn", "deno", "bun",
        "const ", "let ", "var ", "function ", "=>",
        "async ", "await ", "promise", "callback",
        "react", "vue", "angular", "express", "next.js",
        "typescript", "tsx", "jsx",
    ],
    "sql": [
        "sql", "select", "insert into", "update ", "delete from",
        "create table", "alter table", "join", "where",
        "group by", "order by", "having", "index",
        "postgresql", "mysql", "sqlite", "oracle",
    ],
    "devops": [
        "docker", "kubernetes", "k8s", "helm", "terraform",
        "ansible", "jenkins", "ci/cd", "pipeline", "deployment",
        "container", "pod", "service mesh", "istio", "nginx",
        "aws", "azure", "gcp", "cloud",
    ],
    "rust": [
        "rust", "cargo", "rustc", "fn ", "let mut",
        "impl ", "struct ", "enum ", "trait ", "match ",
        "ownership", "borrowing", "lifetime", "unwrap",
    ],
    "go": [
        "golang", "go ", "func ", "goroutine", "channel",
        "package main", "fmt.", "go mod", "interface{}",
    ],
}

# Compile patterns for faster matching
_COMPILED_PATTERNS: dict[str, list[re.Pattern]] = {
    domain: [re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE) for kw in keywords]
    for domain, keywords in _DOMAIN_KEYWORDS.items()
}


class DomainDetector:
    """Detects the knowledge domain of a query or text.

    Uses keyword matching with scoring to determine the most likely domain.
    Supports custom domain registration for extensibility.
    """

    def __init__(self):
        self._custom_domains: dict[str, list[str]] = {}
        logger.info("DomainDetector initialized")

    def detect(self, text: str) -> Optional[str]:
        """Detect the primary domain of a text.

        Args:
            text: The text to classify.

        Returns:
            Domain name (e.g., 'java', 'spring-boot') or None if uncertain.
        """
        scores = self.score_domains(text)
        if not scores:
            return None

        top_domain, top_score = scores[0]
        if top_score < 1:
            return None

        return top_domain

    def detect_multiple(self, text: str, threshold: int = 1) -> list[str]:
        """Detect all matching domains above a score threshold.

        Args:
            text: The text to classify.
            threshold: Minimum keyword hits required.

        Returns:
            List of domain names sorted by relevance.
        """
        scores = self.score_domains(text)
        return [domain for domain, score in scores if score >= threshold]

    def score_domains(self, text: str) -> list[tuple[str, int]]:
        """Score all domains against a text.

        Args:
            text: The text to classify.

        Returns:
            List of (domain, score) tuples sorted by score descending.
        """
        scores = {}
        text_lower = text.lower()

        # Score built-in domains
        for domain, patterns in _COMPILED_PATTERNS.items():
            score = sum(1 for p in patterns if p.search(text_lower))
            if score > 0:
                scores[domain] = score

        # Score custom domains
        for domain, keywords in self._custom_domains.items():
            score = sum(1 for kw in keywords if kw.lower() in text_lower)
            if score > 0:
                scores[domain] = scores.get(domain, 0) + score

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores

    def register_domain(self, name: str, keywords: list[str]):
        """Register a custom domain with keywords.

        Args:
            name: Domain name.
            keywords: List of keywords that indicate this domain.
        """
        self._custom_domains[name] = keywords
        logger.info(f"Registered custom domain '{name}' with {len(keywords)} keywords")

    @property
    def known_domains(self) -> list[str]:
        """List all known domain names."""
        return list(_DOMAIN_KEYWORDS.keys()) + list(self._custom_domains.keys())
