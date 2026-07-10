"""Human-reviewed word sets for semantic geometry evaluation.

The labels are intentionally multilingual and include ambiguous and synthetic
tokens. Gold groups describe the reading a useful map should make easy; they
are evaluation aids, not production taxonomy rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class EvalTerm:
    label: str
    group: str
    description: str = ""


@dataclass(frozen=True)
class EvalDataset:
    name: str
    family: str
    language: str
    terms: tuple[EvalTerm, ...]
    expected_structure: bool = True
    input_modes: tuple[str, ...] = ("bare", "contextual")
    notes: str = ""

    def texts(self, input_mode: str) -> list[str]:
        if input_mode not in self.input_modes:
            raise ValueError(f"{input_mode!r} is not enabled for {self.name}.")
        if input_mode == "bare":
            return [term.label for term in self.terms]
        return [
            f"{term.label}: {term.description}" if term.description else term.label
            for term in self.terms
        ]

    @property
    def groups(self) -> list[str]:
        return [term.group for term in self.terms]

    @property
    def size(self) -> int:
        return len(self.terms)


GroupSpec = tuple[str, str, Sequence[str]]


def _grouped_dataset(
    name: str,
    family: str,
    language: str,
    groups: Iterable[GroupSpec],
    *,
    notes: str = "",
) -> EvalDataset:
    terms = tuple(
        EvalTerm(label=label, group=group, description=description)
        for group, description, labels in groups
        for label in labels
    )
    return EvalDataset(
        name=name,
        family=family,
        language=language,
        terms=terms,
        notes=notes,
    )


DATASETS: tuple[EvalDataset, ...] = (
    _grouped_dataset(
        "animals_en",
        "animals",
        "en",
        (
            ("land_mammal", "a land-dwelling mammal", ("lion", "tiger", "wolf", "elephant", "horse", "bear")),
            ("bird", "a bird species", ("eagle", "owl", "sparrow", "penguin", "flamingo", "parrot")),
            ("aquatic", "an aquatic animal", ("shark", "salmon", "octopus", "jellyfish", "seahorse", "stingray")),
            ("invertebrate", "a small terrestrial invertebrate", ("bee", "butterfly", "ant", "spider", "beetle", "snail")),
        ),
        notes="Balanced English animal subgroups with taxonomic and habitat signals.",
    ),
    _grouped_dataset(
        "animals_tr",
        "animals",
        "tr",
        (
            ("land_mammal", "karada yaşayan bir memeli", ("aslan", "kaplan", "kurt", "fil", "at", "ayı")),
            ("bird", "bir kuş türü", ("kartal", "baykuş", "serçe", "penguen", "flamingo", "papağan")),
            ("aquatic", "suda yaşayan bir hayvan", ("köpekbalığı", "somon", "ahtapot", "denizanası", "denizatı", "vatoz")),
            ("invertebrate", "küçük bir kara omurgasızı", ("arı", "kelebek", "karınca", "örümcek", "böcek", "salyangoz")),
        ),
        notes="Turkish translation of the English animal structure.",
    ),
    _grouped_dataset(
        "plants_en",
        "plants",
        "en",
        (
            ("tree", "a woody tree species", ("oak", "pine", "maple", "birch", "willow")),
            ("flower", "an ornamental flowering plant", ("rose", "tulip", "daisy", "orchid", "lily")),
            ("grain", "an edible cereal crop", ("wheat", "corn", "rice", "barley", "oats")),
            ("herb", "an aromatic culinary herb", ("basil", "mint", "rosemary", "thyme", "sage")),
        ),
    ),
    _grouped_dataset(
        "plants_tr",
        "plants",
        "tr",
        (
            ("tree", "odunsu bir ağaç türü", ("meşe", "çam", "akçaağaç", "huş", "söğüt")),
            ("flower", "süs amaçlı çiçekli bir bitki", ("gül", "lale", "papatya", "orkide", "zambak")),
            ("grain", "yenilebilir bir tahıl ürünü", ("buğday", "mısır", "pirinç", "arpa", "yulaf")),
            ("herb", "aromatik bir mutfak otu", ("fesleğen", "nane", "biberiye", "kekik", "adaçayı")),
        ),
    ),
    _grouped_dataset(
        "living_things_en",
        "living_things",
        "en",
        (
            ("animal", "an animal organism", ("lion", "wolf", "eagle", "owl", "shark", "salmon", "bee", "butterfly", "horse", "octopus", "parrot", "snail")),
            ("plant", "a plant organism", ("oak", "pine", "rose", "tulip", "wheat", "rice", "basil", "mint", "willow", "orchid", "barley", "sage")),
        ),
        notes="Coarse plants-versus-animals separation.",
    ),
    _grouped_dataset(
        "living_things_multilingual",
        "living_things",
        "mixed",
        (
            ("animal", "an animal organism", ("lion", "kaplan", "águila", "Eule", "requin", "somon", "abeja", "kelebek", "horse", "ahtapot", "perroquet", "Schnecke")),
            ("plant", "a plant organism", ("oak", "çam", "rosa", "Tulpe", "blé", "pirinç", "albahaca", "nane", "willow", "orkide", "Gerste", "sauge")),
        ),
        notes="English, Turkish, Spanish, German, and French labels mixed in one map.",
    ),
    _grouped_dataset(
        "public_figures_international_en",
        "public_figures",
        "en",
        (
            ("science", "a scientist or technical pioneer", ("Albert Einstein", "Marie Curie", "Charles Darwin", "Isaac Newton", "Galileo Galilei", "Ada Lovelace")),
            ("politics", "a political leader or statesperson", ("Nelson Mandela", "Mahatma Gandhi", "Winston Churchill", "Angela Merkel", "Mustafa Kemal Atatürk", "George Washington")),
            ("arts", "an artist, writer, or composer", ("William Shakespeare", "Frida Kahlo", "Pablo Picasso", "Wolfgang Amadeus Mozart", "Leo Tolstoy", "Virginia Woolf")),
            ("sport", "an internationally known athlete", ("Serena Williams", "Lionel Messi", "Muhammad Ali", "Usain Bolt", "Simone Biles", "Pelé")),
        ),
    ),
    _grouped_dataset(
        "public_figures_us_en",
        "public_figures",
        "en",
        (
            ("politics", "a United States political figure", ("Abraham Lincoln", "Franklin D. Roosevelt", "John F. Kennedy", "Eleanor Roosevelt", "Ruth Bader Ginsburg")),
            ("science", "a United States scientist or inventor", ("Benjamin Franklin", "Thomas Edison", "Grace Hopper", "Katherine Johnson", "George Washington Carver")),
            ("arts", "a United States artist, author, or musician", ("Maya Angelou", "Ernest Hemingway", "Georgia O'Keeffe", "Louis Armstrong", "Aretha Franklin")),
            ("sport", "a United States athlete", ("Jackie Robinson", "Billie Jean King", "Michael Jordan", "Jesse Owens", "Katie Ledecky")),
        ),
    ),
    _grouped_dataset(
        "public_figures_tr",
        "public_figures",
        "tr",
        (
            ("politics", "Türkiye'den bir devlet veya siyaset insanı", ("Mustafa Kemal Atatürk", "İsmet İnönü", "Turgut Özal", "Bülent Ecevit", "Halide Edib Adıvar")),
            ("science", "Türkiye'den bir bilim insanı", ("Cahit Arf", "Aziz Sancar", "Gazi Yaşargil", "Fuat Sezgin", "Canan Dağdeviren")),
            ("arts", "Türkiye'den bir yazar, sanatçı veya müzisyen", ("Yaşar Kemal", "Orhan Pamuk", "Nâzım Hikmet", "Zeki Müren", "Barış Manço")),
            ("sport", "Türkiye'den bir sporcu", ("Naim Süleymanoğlu", "Hidayet Türkoğlu", "Mete Gazoz", "Busenaz Sürmeneli", "Kenan Sofuoğlu")),
        ),
    ),
    _grouped_dataset(
        "public_figures_us_tr_mixed",
        "public_figures",
        "mixed",
        (
            ("politics", "a political leader / bir siyaset insanı", ("Abraham Lincoln", "Franklin D. Roosevelt", "Ruth Bader Ginsburg", "Mustafa Kemal Atatürk", "İsmet İnönü", "Bülent Ecevit")),
            ("science", "a scientist / bir bilim insanı", ("Grace Hopper", "Katherine Johnson", "George Washington Carver", "Cahit Arf", "Aziz Sancar", "Canan Dağdeviren")),
            ("arts", "an artist or writer / bir sanatçı veya yazar", ("Maya Angelou", "Georgia O'Keeffe", "Louis Armstrong", "Yaşar Kemal", "Nâzım Hikmet", "Barış Manço")),
            ("sport", "an athlete / bir sporcu", ("Jackie Robinson", "Billie Jean King", "Michael Jordan", "Naim Süleymanoğlu", "Mete Gazoz", "Busenaz Sürmeneli")),
        ),
        notes="Domain should dominate country and language.",
    ),
    _grouped_dataset(
        "historic_events_global_en",
        "historic_events",
        "en",
        (
            ("world_war", "an event within the two world wars", ("Assassination of Archduke Franz Ferdinand", "Battle of the Somme", "Armistice of 1918", "Invasion of Poland", "Battle of Stalingrad", "D-Day landings")),
            ("revolution", "a political revolution", ("American Revolution", "French Revolution", "Haitian Revolution", "Russian Revolution", "Chinese Revolution", "Iranian Revolution")),
            ("rights_independence", "a civil-rights or national-independence milestone", ("Indian Independence", "March on Washington", "Civil Rights Act of 1964", "End of apartheid", "Ghanaian Independence", "Women's suffrage in New Zealand")),
            ("science_exploration", "a scientific or exploration milestone", ("Gutenberg printing press", "Darwin publishes On the Origin of Species", "First powered flight", "Discovery of penicillin", "Apollo 11 Moon landing", "Birth of the World Wide Web")),
        ),
    ),
    _grouped_dataset(
        "historic_events_tr",
        "historic_events",
        "tr",
        (
            ("ottoman", "Osmanlı siyasi ve askerî tarihinden bir olay", ("Osmanlı Beyliği'nin kuruluşu", "İstanbul'un fethi", "Mohaç Meydan Muharebesi", "Lale Devri", "Tanzimat Fermanı")),
            ("national_struggle", "Millî Mücadele ve Cumhuriyet'in kuruluşundan bir olay", ("Samsun'a çıkış", "Erzurum Kongresi", "Sivas Kongresi", "Sakarya Meydan Muharebesi", "Cumhuriyet'in ilanı")),
            ("reform", "Türkiye'nin modernleşme tarihinden bir reform", ("Harf Devrimi", "Medeni Kanun'un kabulü", "Kadınlara seçme ve seçilme hakkı", "Üniversite Reformu", "Çok partili hayata geçiş")),
            ("modern", "Türkiye'nin yakın tarihinden bir toplumsal veya siyasi olay", ("1960 askerî darbesi", "1974 Kıbrıs Harekâtı", "1980 askerî darbesi", "1999 Marmara depremi", "15 Temmuz darbe girişimi")),
        ),
    ),
    EvalDataset(
        name="ambiguous_animals_en",
        family="adversarial",
        language="en",
        terms=tuple(
            EvalTerm(label, group, description)
            for label, group, description in (
                ("bat", "mammal", "the nocturnal flying mammal"),
                ("mole", "mammal", "the burrowing mammal"),
                ("seal", "mammal", "the marine mammal"),
                ("jaguar", "mammal", "the spotted big cat"),
                ("crane", "bird", "the long-legged wading bird"),
                ("turkey", "bird", "the large ground-dwelling bird"),
                ("swift", "bird", "the fast-flying bird"),
                ("kiwi", "bird", "the flightless New Zealand bird"),
                ("bass", "aquatic", "the freshwater or marine fish"),
                ("ray", "aquatic", "the flat-bodied cartilaginous fish"),
                ("sole", "aquatic", "the flatfish"),
                ("tang", "aquatic", "the tropical reef fish"),
                ("python", "reptile", "the large constricting snake"),
                ("cobra", "reptile", "the venomous hooded snake"),
                ("gecko", "reptile", "the small climbing lizard"),
                ("monitor", "reptile", "the large monitor lizard"),
            )
        ),
        notes="Bare labels contain strong non-animal senses; descriptions disambiguate them.",
    ),
    _grouped_dataset(
        "small_animals_en",
        "small_set",
        "en",
        (
            ("mammal", "a land mammal", ("lion", "tiger")),
            ("bird", "a bird", ("eagle", "owl")),
            ("aquatic", "an aquatic animal", ("shark", "salmon")),
        ),
        notes="Six-item set for small-sample behavior.",
    ),
    EvalDataset(
        name="nonsense_flat",
        family="nonsense",
        language="synthetic",
        terms=tuple(
            EvalTerm(label, "unstructured")
            for label in (
                "zorfel", "plimnax", "qavito", "brundek", "wexali", "tromfip", "yuldra", "kespong",
                "navrix", "jophal", "curnez", "vaskim", "drelpo", "huxari", "bemqot", "sivlup",
            )
        ),
        expected_structure=False,
        input_modes=("bare",),
        notes="Invented tokens should not produce a confident multi-cluster story.",
    ),
    EvalDataset(
        name="animals_with_nonsense",
        family="adversarial",
        language="mixed",
        terms=tuple(
            [
                EvalTerm("lion", "mammal", "a land mammal"), EvalTerm("tiger", "mammal", "a land mammal"),
                EvalTerm("wolf", "mammal", "a land mammal"), EvalTerm("bear", "mammal", "a land mammal"),
                EvalTerm("eagle", "bird", "a bird"), EvalTerm("owl", "bird", "a bird"),
                EvalTerm("sparrow", "bird", "a bird"), EvalTerm("parrot", "bird", "a bird"),
                EvalTerm("shark", "aquatic", "an aquatic animal"), EvalTerm("salmon", "aquatic", "an aquatic animal"),
                EvalTerm("octopus", "aquatic", "an aquatic animal"), EvalTerm("stingray", "aquatic", "an aquatic animal"),
                EvalTerm("zorfel", "noise"), EvalTerm("plimnax", "noise"),
                EvalTerm("qavito", "noise"), EvalTerm("brundek", "noise"),
            ]
        ),
        notes="Meaningful groups plus four invented outliers.",
    ),
)


def dataset_by_name(name: str) -> EvalDataset:
    for dataset in DATASETS:
        if dataset.name == name:
            return dataset
    raise KeyError(name)


def validate_datasets() -> None:
    names = [dataset.name for dataset in DATASETS]
    if len(names) != len(set(names)):
        raise ValueError("Dataset names must be unique.")
    for dataset in DATASETS:
        labels = [term.label for term in dataset.terms]
        if len(labels) != len(set(labels)):
            raise ValueError(f"Labels must be unique within {dataset.name}.")
        if dataset.size < 4:
            raise ValueError(f"{dataset.name} needs at least four terms.")
        if dataset.expected_structure and len(set(dataset.groups)) < 2:
            raise ValueError(f"{dataset.name} needs at least two gold groups.")


validate_datasets()
