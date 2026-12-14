# Diploide Entwicklungsgenetik, emergente funktionelle Dominanz und meiotische Rekombination in evolvierenden rekurrenten neuronalen Steuerungsnetzen

**Martin Schweizer**  
Luminea Research — Unabhängige KI-Forschung, München  
`schweizer@luminea-research.org` · [https://luminea-research.org](https://luminea-research.org)

**Ausführbare Präregistrierung (eingefroren vor Holdout-Start):** `v0.1.0-preregistration` ([`10.5281/zenodo.25094650`](https://doi.org/10.5281/zenodo.25094650); Concept-DOI [`10.5281/zenodo.25094649`](https://doi.org/10.5281/zenodo.25094649))  
**Repository:** [https://github.com/Luminea-Research/karyon](https://github.com/Luminea-Research/karyon) · **Version:** `v1.0.0` (14. Dezember 2026)

---

## Zusammenfassung

In unserer vorangegangenen präregistrierten Studie (*Project Chiasma*, `10.5281/zenodo.25087323`) beeinträchtigte direktes haploides Teilgraphen-Crossover auf fertigen rekurrenten Gewichtsmatrizen die Anpassung bereits in einer statischen Einzelaufgaben-Umwelt (`-0,0924`). In dieser Arbeit untersuchen wir **positionshomologe diploide Chromosomen (`2n`) mit indirekter Entwicklungs-Morphogenese** über `16` präregistrierte Arme, `100` Holdout-Welten (`90.001..90.100`), Tragfähigkeit $N_{\max} = 1.024$ und $G_{\text{end}} = 5.760$ Generationen ($9{,}44 \times 10^9$ simulierte Organismen-Lebensläufe). Jedes Steuerungsnetz mit `48` Neuronen entwickelt sich aus `64` chromosomalen Loci (`128` Allelen) über sechs Schritte der Genregulation, Kacser–Burns-Sättigung, kooperative Bindung und Rezeptor-Ligand-Verdrahtung. Nach der eingefrorenen Entscheidungsregel ($\alpha_+ = 0{,}025$ über drei Intersection-Union-Säulen; $\alpha_- = 0{,}025$ über vier Schadenstests) ergibt die Studie **Wahrheitstabellen-Zeile 2 (`CONFIRMED_REGIME_SPECIFIC`)** ohne Holm-signifikanten Schaden (wobei statisches `E1` einen nominalen negativen Trend zeigt: $\Delta = -0{,}0621$, einseitig $p_{\text{raw}} = 0{,}0126$, $p_{\text{Holm}} = 0{,}0504$). Auf dem diploiden Entwicklungsgenom liegen Meiose und Apomixis in der statischen Kontrolle `E0` praktisch gleichauf ($\Delta\bar{Y}_{\text{late}} = -0{,}0006$); der präregistrierte Wilcoxon-TOST innerhalb $\pm 0{,}02425$ erreicht knappe Äquivalenz ($p_{\text{TOST}} = 0{,}0463$), der parametrische $t$-TOST hingegen nicht ($p = 0{,}0740$). Unter irreversibler, partiell rezessiver Mutationslast (`E1-Load`, $h_d = 0{,}25$, $N_e h_d s_d \approx 4{,}9$) übertrifft Meiose die Apomixis signifikant (**Säule $P_3$**: $+0{,}1269$, $d_z = +0{,}5289$, $p_{\text{Holm}} = 2{,}90 \times 10^{-7}$), hält $k_{\min} = 0{,}00$ in `100/100` Welten gegenüber $22{,}08$ bei Apomixis und bestätigt, dass klassische populationsgenetische Reinigung direkt auf neuronale Fitness durchschlägt. Ohne gerichtete Defektlast bestätigt obligate Meiose dagegen weder $P_1$ noch $P_2$; `1n`-Haploide übertreffen `2n`-Sexuell sowohl in `E1` ($-0{,}0896$, $p_{\text{Holm}} = 0{,}0142$) als auch in `E2` ($-0{,}0632$, $p_{\text{Holm}} = 1{,}39 \times 10^{-4}$), am plausibelsten infolge der halbierten Zygoten-Mutationsrate ($U_{1n} = \frac{1}{2} U_{2n}$); und ein elterngesteuerter Modifier sinkt in `E0` wie `E2` durch die intrinsischen 2:1-Übertragungskosten der Meiose auf $0{,}12\,\%\text{–}0{,}16\,\%$.

---

## 1. Einleitung

Biologische geschlechtliche Fortpflanzung zerschneidet keine ausgewachsenen Nervensysteme, um fremde Teilgraphen zusammenzufügen. Stattdessen vererben Organismen homologe Chromosomen, deren Gene durch gemeinsame Abstammung feste Genompositionen einnehmen, während neuronale Schaltkreise indirekt über Genregulation und Rezeptor-Ligand-Verdrahtung durch einen kompakten genetischen Flaschenhals entstehen (Zador, 2019; Kovács, Barabási & Barabási, 2020). In *Project Chiasma* (Schweizer, 2026) zeigte sich, dass direktes haploides Fiedler-Teilgraphen-Crossover auf rekurrenten Netzen variabler Topologie den Netto-Lebenszeitertrag bereits in einer glatten, epistasisfreien Umwelt senkte (`E0`: $\Delta Y_{\text{CG}} = -0{,}0924$, $p = 9{,}77 \times 10^{-9}$), weil das Auftrennen rückgekoppelter Schleifen eingespielte Dynamiken zerstört. Während NEAT (Stanley & Miikkulainen, 2002) strukturelle Fehlausrichtungen direkter Kodierungen über historische Innovationsnummern mindert, verbinden biologische Eukaryoten Positionshomologie mit Diploidie (`2n`), emergenter Dominanz und indirekter Entwicklung.

In der diploiden Genetik erfordert Dominanz keine explizite Zusatzregel: Addieren sich die Produktmengen zweier Allele am selben Locus auf einer sättigenden Dosis-Wirkungs-Kurve, genügt häufig bereits ein intaktes Allel für eine nahezu volle Aktivität (*Haplosuffizienz*; Kacser & Burns, 1981). Für Allele mit gegensätzlichen Funktionen unter wechselnder Selektion zeigt die Populationsgenetik zudem, dass langfristige Polymorphie ohne Segregationsverlust eine zustandsabhängige *Dominanzumkehr* voraussetzt (Haldane & Jayakar, 1963; Curtsinger, Service & Prout, 1994). Diese entsteht, wenn cis-regulatorische Promotoren auf Entwicklungssignale reagieren und Genprodukte kooperativ um Bindung konkurrieren.

Gleichzeitig unterscheidet die Evolutionstheorie drei Selektionsdrücke, die meiotische Rekombination gegenüber asexueller Klonierung (`2n` Apomixis) begünstigen können: (i) **kombinatorische Zusammenführung nach Fisher–Muller** von vorteilhaften Allelen und Genduplikationen aus getrennten Linien (Desai & Fisher, 2007), wobei obligate Rekombination auf statischen Gipfeln zugleich ko-adaptierte Genkombinationen wieder aufbricht (Barton, 1995; Weissman, Feldman & Fisher, 2010); (ii) **mehrachsig wechselnde Selektion**, bei der latente genetische Varianten über Umweltwechsel hinweg neu kombiniert werden müssen (Otto & Michalakis, 1998); sowie (iii) **Reinigung partiell rezessiver schädlicher Mutationslast** in endlichen Populationen mit Überlebensschwellen (Haigh, 1978; Simmons & Crow, 1977; Kondrashov, 1988; Otto & Goldstein, 1992). Diesen möglichen Vorteilen stehen die intrinsischen Kosten der Sexualität gegenüber: sowohl die demografischen zweifachen Kosten der Männchen als auch die **genetischen Kosten der Meiose**, da ein apomiktischer Elternteil zwei Kopien seiner Allele pro Nachkommen weitergibt statt einer (Williams, 1975; Maynard Smith, 1978).

### 1.1 Präregistrierte Leitthese und kausale Abgrenzung

*Project Karyon* (V5.1; ausführbare Präregistrierung `10.5281/zenodo.25094650`) prüft auf einem positionshomologen diploiden Entwicklungsgenom (`2n`) folgende Leitthese:

> **Leitthese ($T_{\text{Karyon}}$):** Entstehen rekurrente neuronale Steuerungsnetze deterministisch aus einem `2n`-Chromosomengenom über Genregulation und Rezeptor-Ligand-Morphogenese, erzielt geschlechtliche Fortpflanzung (meiotische Segregation, homologes Chiasma-Crossing-over und Befruchtung) gegenüber asexueller Apomixis auf demselben `2n`-Substrat — bei gleicher Tragfähigkeit ($N_{\max} = 1.024$), gleicher Mutationsrate pro Zygote ($U_{2n}$) und gleicher Turnierselektion — einen signifikant höheren superzyklus-integrierten Netto-Lebenszeitertrag $\bar{Y}_{\text{late}}$ in mindestens einem von drei Selektionsregimen: ($P_1$) kombinatorische Drei-Aufgaben-Umwelt (`E1`), ($P_2$) zweiachsiger inkommensurabler Epochenwechsel (`E2`) oder ($P_3$) irreversible, partiell rezessive metabolische Defektlast (`E1-Load`), ohne in irgendeinem Regime einschließlich der statischen Einzelaufgaben-Kontrolle `E0` signifikanten Rekombinationsschaden zu verursachen.

Um die kausale Zuordnung strikt auf Genetik und Entwicklung zu begrenzen, sind lebenslange synaptische Plastizität, aktive Blickfeldverdeckung und soziale Signal-Koevolution in allen `16` Armen deaktiviert.

![Abbildung 1: Diploider Karyotyp, Rezeptor-Ligand-Entwicklungsmodell und präregistrierte 16-Arm-Versuchsmatrix von Project Karyon (V5).](figures/fig0_karyon_architecture_de.svg)

---

## 2. Methodik

### 2.1 Diploider Karyotyp, Positionshomologie und homozygote Gründer

Jeder diploide Organismus trägt $C = 4$ homologe Chromosomenpaare mit je $L = 16$ festen Locus-Plätzen (`64` Loci, `128` Allele; Abbildung 1A). Pro unabhängiger Welt $w$ wird einmal ein gemeinsamer Ahnen-Haplotyp $G^{(0)}(w)$ gezogen; jedes Gründerindividuum $p \in \{1, \dots, N_{\max}\}$ startet homozygot mit kleiner stehender Variation $\delta_p \sim \mathcal{N}(0, \sigma_{\text{init}}^2)$ ($\sigma_{\text{init}} = 0{,}05$) identisch auf beiden Homologen ($G_{p,1} = G_{p,2} = G^{(0)}(w) + \delta_p$; in `1n`-Kontrollen $G_{p,1} = G^{(0)}(w) + \delta_p$). Jeder Locus $g = (c, \ell)$ ist daher über alle Individuen hinweg positionshomolog.

Jedes Allel $(a, c, \ell)$ besitzt `3` diskrete `int8`-Felder (`cls` $\in \{\text{TF}, \text{LIG}, \text{REC}, \text{IO\_IN}, \text{IO\_OUT}, \text{PHY}\}$, Zieladresse `addr` $\in \mathbb{Z}_{\ge 0}$, Status `on` $\in \{0, 1\}$) und `22` kontinuierliche `float32`-Parameter (`1.408` haploide Parameter pro Gamet): Promotor-Affinitäten $\text{prom} \in \mathbb{R}^{12}$ (`8` Transkriptionsfaktoren plus `4` Morphogene), Grundablesung $\text{basal} \in \mathbb{R}$, nichtnegative Produktmenge $\kappa \in \mathbb{R}_{\ge 0}$ ($\kappa = 0$ entspricht einem Null-Allel) und Funktionsvektor $\text{code} \in \mathbb{R}^8$. Die Positionen $\ell \in \{3, 8, 13\}$ jedes Chromosoms sind stumme Reserve-Slots (`on = 0`, `12` gesamt), gleichmäßig eingestreut zwischen `52` aktive Loci (`8 TF`, `10 LIG`, `10 REC`, `14 IO_IN`, `6 IO_OUT`, `4 PHY`), sodass jede Genklasse maximal zwei Plätze von einem freien Duplikations-Slot entfernt liegt.

### 2.2 Entwicklungsabbildung $\Phi$ und skalierungsgleiche Dosierungskontrollen

Das Steuerungsnetz umfasst $N_{\text{neu}} = 48$ rekurrente Neuronen auf einem festen $6 \times 8$-Gewebegitter $\xi_i \in [-1, 1]^2$ (`3.216` Phänotyp-Parameter). Jedes Neuron $i$ sieht ein festes 4D-Morphogenfeld $m_i = [\xi_{i,1}, \xi_{i,2}, \exp(-2\|\xi_i\|^2), m_{\text{env}}]^\top$, wobei $m_{\text{env}} \in [-1, 1]$ das Geburts-Umweltregime kodiert (`0` in `E0` und `E1`; `{(+1,0), (+1/3), (-1/3), (-1,0)}` über die vier Regime-Kombinationen in `E2`), sowie den 8D-Transkriptionsfaktor-Zustand $z_i^{(\tau)} \in [-1, 1]^8$ mit $z_i^{(0)} = 0$.

In Entwicklungsschritt $\tau \in \{0, \dots, T_{\text{dev}}\}$ ($T_{\text{dev}} = 6$) erzeugt Allel $a \in \{1, 2\}$ an Locus $g$ die Produktmenge
$$e_{iga}^{(\tau)} = \text{on}_{ga} \cdot \sigma\!\left(\text{basal}_{ga} + \text{prom}_{ga}^\top [z_i^{(\tau)};\; m_i]\right), \qquad d_{iga}^{(\tau)} = \kappa_{ga}\, e_{iga}^{(\tau)} \ge 0$$
Mit der Hill-Funktion $f_{\text{Hill}}(u) = u^h / (K_d^h + u^h)$ ($h = 2$, $K_d = 0{,}5$; Haplosuffizienz $X_{+0} > \frac{1}{2} X_{++}$ gilt exakt für $d_0 > K_d / \sqrt{2} \approx 0{,}354$) werden drei genetische Vergleichsbedingungen so definiert, dass **jeder Homozygote ($G_1 = G_2$) in allen drei Bedingungen bit-identische Gewichtsmatrizen bildet**:

1. **Diploid mit kooperativer Hill-Dominanz (`2n_hill`, Hauptmodell):**
   $$X_{ig}^{(\tau)} = f_{\text{Hill}}\!\left(d_{ig1}^{(\tau)} + d_{ig2}^{(\tau)}\right), \qquad \bar{c}_{ig}^{(\tau)} = \frac{\big(d_{ig1}^{(\tau)}\big)^2 \text{code}_{g1} + \big(d_{ig2}^{(\tau)}\big)^2 \text{code}_{g2}}{\big(d_{ig1}^{(\tau)}\big)^2 + \big(d_{ig2}^{(\tau)}\big)^2}$$
   *(mit $\bar{c}_{ig}^{(\tau)} = \frac{1}{2}(\text{code}_{g1} + \text{code}_{g2})$ falls $d_{ig1}^{(\tau)} + d_{ig2}^{(\tau)} \le 10^{-12}$).* Durch die quadratische Kooperativität ($\gamma_{\text{coop}} = 2$) setzt sich das stärker abgelesene Allel funktionell durch, statt gegensätzliche Codes zu einem 50:50-Mittelwert aufzuheben.
2. **Diploid ohne Dominanz (`2n_linear`, Arme `A07`, `A12`, strikt $h_{\text{dom}} = 0{,}5$):**
   $$X_{ig}^{(\tau)} = \frac{1}{2} f_{\text{Hill}}\!\left(2 d_{ig1}^{(\tau)}\right) + \frac{1}{2} f_{\text{Hill}}\!\left(2 d_{ig2}^{(\tau)}\right), \qquad \bar{c}_{ig}^{(\tau)} = \frac{d_{ig1}^{(\tau)} \text{code}_{g1} + d_{ig2}^{(\tau)} \text{code}_{g2}}{d_{ig1}^{(\tau)} + d_{ig2}^{(\tau)}}$$
3. **Haploid-Kontrolle (`1n_haploid`, Arme `A06`, `A11`):**
   $$X_{ig}^{(\tau)} = f_{\text{Hill}}\!\left(2 d_{ig1}^{(\tau)}\right), \qquad \bar{c}_{ig}^{(\tau)} = \text{code}_{g1}$$

Für $\tau < T_{\text{dev}}$ aktualisieren sich die Transkriptionsfaktoren ($r = 0..7$, $\lambda_{\text{dev}} = 0{,}5$) gemäß $z_{i,r}^{(\tau+1)} = (1 - \lambda_{\text{dev}}) z_{i,r}^{(\tau)} + \lambda_{\text{dev}} \tanh(\sum_{g:\text{cls}=\text{TF},\,\text{addr}=r} \bar{c}_{ig,0}^{(\tau)} X_{ig}^{(\tau)})$. Bei $\tau = T_{\text{dev}}$ ergeben Liganden- und Rezeptorprofile $L_i, R_j \in \mathbb{R}^8$ die latente Affinitätsmatrix $\tilde{W}_{ij} = g_W \langle L_i, R_j \rangle$ ($g_W = 1{,}15$, $\operatorname{rank}(\tilde{W}) \le 8$) und nach Weichschwelle die spärliche Synapsenmatrix $W_{ij} = \operatorname{sign}(\tilde{W}_{ij}) \max(0, |\tilde{W}_{ij}| - \tau_W)$ ($\tau_W = 0{,}12$). Sensor-, Motor-, Bias- und Zeitkonstanten-Kopplungen summieren $\bar{c}_{jg,0} X_{jg}$ über die adressierten Loci. Während der `64` Lebenszeit-Ticks laufen alle Netze ohne synaptische Plastizität gemäß $h_t = (1-\alpha)\odot h_{t-1} + \alpha\odot\tanh(b + (W^{\text{in}})^\top o_t + W^\top h_{t-1})$ und $a_t = \tanh((W^{\text{out}})^\top h_t) \in (-1,1)^3$.

### 2.3 Fortpflanzungsoperatoren, Modifier-Locus und Mutationskonvention

* **Meiose (`sexual`):** Pro Bivalent $c \in \{0..3\}$ wird $n_c = \min(15, 1 + \text{Poisson}(0{,}5))$ gezogen (`1` obligates Chiasma); Bruchpunkte liegen gleichverteilt ohne Zurücklegen in den `15` Lücken, Start-Homolog $a_0 \in \{1, 2\}$ unabhängig je Chromosom ($r = 0{,}5$). Zwei Gameten getrennter Turnier-Eltern $P_1 \neq P_2$ bilden die `2n`-Zygote.
* **Apomixis (`apomixis`):** Mitotische Kopie beider Homologe von $P_1$ ohne Meiose.
* **Freier Habitat-Loci-Shuffle (`free_shuffle`, Arm `A05`):** Gamet 1 stammt per Meiose von $P_1$; jeder der `64` Loci von Gamet 2 wird unabhängig aus einem zufälligen Überlebenden desselben Habitats gezogen (identische lokale Allelfrequenzen, aber Chromosomenkopplung $r = 0{,}5$ aufgehoben).
* **Evolvierbarer Rekombinations-Modifier (`modifier`, Arme `A10`, `A15`):** Ein ungekoppelter neutraler diploider Locus $(m_{\text{sex},1}, m_{\text{sex},2})$ bestimmt $p_{\text{sex}}(P_1) = \sigma(m_{\text{sex},1} + m_{\text{sex},2})$ (Start $0{,}50$) mit symmetrischer Gauß-Mutation $\mathcal{N}(0, 0{,}04^2)$ auf der unbeschränkten Logit-Skala.
* **Mutationskonvention (`2n` vs. `1n`):** Nach Otto und Goldstein (1992) sind Mutationsraten **pro Allelkopie** angeglichen ($\mu_{\text{prom}} = 0{,}016$, $\mu_{\text{code}} = 0{,}008$ mit $\sigma_{\text{mut}} = 0{,}06$, $\mu_{\text{null}} = 1{,}6 \times 10^{-4}$, $\mu_{\text{dup}} = 1{,}2 \times 10^{-4}$ in Nachbarslots $\ell \pm 1$, $\mu_{\text{del}} = 8 \times 10^{-5}$, $\mu_{\text{addr}} = 4 \times 10^{-5}$). Damit tragen alle `2n`-Arme identische Raten pro Zygote ($U_{2n,\text{Punkt}} \approx 3{,}07$), während `1n`-Haploide die halbe Zygotenlast ($U_{1n} = \frac{1}{2} U_{2n}$) ohne Dominanzmaskierung tragen.

### 2.4 Umweltregime (`E0`, `E1`, `E2`, `E1-Load`), Demografie und Versuchsmatrix

Um den Allmende-Widerspruch aus *Project Chiasma* auszuschließen, agiert jeder Organismus über `64` Ticks in einer eigenen lokalen 2D-Zelle $[-1{,}6;\; 1{,}6]^2$ (`14` egozentrische Sensorkanäle, `3` Aktoren):
1. **`E0` (Statische Kontrolle):** Vier Nahrungsquellen (`+0,030` je Aufnahme), keine Toxine, keine Puls-Verdeckung, keine Thermowellen, $m_{\text{env}} = 0$.
2. **`E1` (Kombinatorik — drei gleichzeitige Teilaufgaben):** (A) **2D-XOR-Diskrimination** zwischen zwei essbaren Quellen ($S_1 S_2 = -1$, `+0,220`) und zwei Toxinen ($S_1 S_2 = +1$, `-0,195`); (B) **rekurrentes Arbeitsgedächtnis** zu einer Signalquelle (`+0,260`), die nur alle `8` Ticks für `1` Tick aufleuchtet; (C) **kontextabhängige Thermoregulation** in einer durchziehenden Gefahrenwelle (`Abzug 0,0045/Tick` ohne Schutz $a_{t,2} \to +1$, bei quadratischen Aktorkosten $0{,}0010\, a_{t,2}^2$); $m_{\text{env}} = 0$.
3. **`E2` (Zweiachsiger inkommensurabler Epochenwechsel):** Achse 1 schaltet XOR-Polarität und gepulste Sensorkanäle alle $T_1 = 160$ Generationen um (volle Periode $320$ Generationen); Achse 2 schaltet die Thermoschutz-Polarität alle $T_2 = 240$ Generationen um (volle Periode $480$ Generationen), sodass alle vier Regime-Kombinationen über einen gemeinsamen Superzyklus von $\operatorname{kgV}(320, 480) = 960$ Generationen durchlaufen werden (`6` volle Superzyklen über $G_{\text{end}} = 5.760$).
4. **`E1-Load` (Irreversible, partiell rezessive metabolische Last):** Auf `E1` trägt jedes Allel einen nicht-rückmutierenden Defektzähler $d_{a,c,\ell} \in \mathbb{Z}_{\ge 0}$ ($\mu_{\text{defect}} = 3{,}0 \times 10^{-4}$ pro Allel, $U_{d,2n} = 0{,}0384$, $\mu_{\text{back}} = 0$, $s_d = 0{,}040$, $h_d = 0{,}25$):
   $$\Delta E_{\text{load}} = -s_d \sum_{c=0}^3 \sum_{\ell=0}^{15} \Big(\min(d_{1,c,\ell}, d_{2,c,\ell}) + h_d\, |d_{1,c,\ell} - d_{2,c,\ell}|\Big)$$

Jede Welt umfasst `4` Habitate à $K_{\text{hab}} = 256$ Plätzen ($N_{\max} = 1.024$) mit fester 6-Schritt-Folge: Morphogenese $\to$ `64`-Tick-Lebenszeit $\to$ Überlebensschwelle $E_{\text{end}} = 0{,}65 + Y_{\text{net}} > 0{,}15$ $\to$ symmetrische Migration ($m_{\text{mig}} = 0{,}04$) $\to$ lokale Beverton–Holt-Rekrutierung ($f_0 = 2{,}80$; in anisogamem `A16` gebären nur Weibchen $N_\female$, sodass $f_{\text{eff}} = 1{,}40$ mit analytischer Überlebensschwelle $p_{\text{surv,crit}} = 71{,}4\,\%$) und Turnierselektion ($k_{\text{tour}} = 3$, gedeckelt auf `4` volle Genom-Äquivalente pro Elternteil) $\to$ Meiose/Apomixis und Mutation. Da für sexuelle und klonale Arme unterschiedliche genealogische $N_e$-Formeln verwendet werden, sind $\bar{N}_e$-Werte nur innerhalb desselben Modus direkt vergleichbar. Tabelle 1 fasst alle `16` Arme zusammen.

| Arm | Regime | Ploidie & Dosierung | Fortpflanzung | Isolierte Kausalfrage |
| :---: | :---: | :--- | :--- | :--- |
| `A01` | `E0` | `2n` Koop.-Hill | Apomixis | Statische Klon-Referenz |
| `A02` | `E0` | `2n` Koop.-Hill | Sexuell (Meiose) | Statische Rekombinationslast & TOST (`A02 − A01`) |
| `A03` | `E1` | `2n` Koop.-Hill | Apomixis | Kombinatorik-Referenz ohne Meiose |
| `A04` | `E1` | `2n` Koop.-Hill | Sexuell (Meiose) | **Primärsäule $P_1$:** Kombinatorische Meiose (`A04 − A03`) |
| `A05` | `E1` | `2n` Koop.-Hill | Freier Loci-Shuffle | `S2`: Chromosomenkopplung gegen freies Mischen (`A04 − A05`) |
| `A06` | `E1` | `1n` Haploid | Klonal | `S5a`: Ploidie-Vergleich in statischem `E1` (`A04 − A06`) |
| `A07` | `E1` | `2n` Linear ($h_{\text{dom}}=0{,}5$) | Sexuell (Meiose) | `S3`: Beitrag kooperativer Hill-Dominanz in `E1` (`A04 − A07`) |
| `A08` | `E2` | `2n` Koop.-Hill | Apomixis | Zweiachsige Epochen-Referenz ohne Meiose |
| `A09` | `E2` | `2n` Koop.-Hill | Sexuell (Meiose) | **Primärsäule $P_2$:** Zyklische Meiose (`A09 − A08`) |
| `A10` | `E0` | `2n` Koop.-Hill + $p_{\text{sex}}$ | Evolvierbar ($p_0=0{,}50$) | Neutrale statische Drift-Referenz für Modifier |
| `A11` | `E2` | `1n` Haploid | Klonal | `S5b`: Ploidie-Vergleich unter Epochenwechsel (`A09 − A11`) |
| `A12` | `E2` | `2n` Linear ($h_{\text{dom}}=0{,}5$) | Sexuell (Meiose) | `S4`: Beitrag funktioneller Dominanz in `E2` (`A09 − A12`) |
| `A13` | `E1-Load` | `2n` Koop.-Hill | Apomixis | Defektlast-Akkumulation ohne Meiose |
| `A14` | `E1-Load` | `2n` Koop.-Hill | Sexuell (Meiose) | **Primärsäule $P_3$:** Meiotische Reinigung (`A14 − A13`) |
| `A15` | `E2` | `2n` Koop.-Hill + $p_{\text{sex}}$ | Evolvierbar ($p_0=0{,}50$) | `S6`: Elterngesteuerter Sex-Rate-Modifier (`A15 − A10`) |
| `A16` | `E2` | `2n` Koop.-Hill ($\female/\male$) | Sexuell (2×-Kosten) | `S7`: Unkonfundierte zweifache Männchen-Kosten (`A16 − A08`) |

### 2.5 Vorab-Validierungen (Stufe 1a), Vollzeit-Kalibrierung (Stufe 2b) und Statistik

Vor dem ersten Holdout-Lauf bestand die Engine `12/12` biologische Genetik-Gates und wurde ausschließlich an den vier klonalen Armen (`A01, A03, A08, A13`) über die vollen `5.760` Generationen auf `16` separaten Pilotwelten (`10.001..10.016`) kalibriert (Tabelle 2). Dabei korrigierte die Vollzeit-Kalibrierung `e0_food_yield` epistasis-neutral von `0,095` (`+0,869`) auf `0,030` (`+0,1347`), womit `E0` zwischen `E1` (`+0,1770`) und `E2` (`-0,0485`) lag, die Gesamtspannweite (`0,2255`) das ursprünglich geplante `≤ 0,10`-Band jedoch verfehlte (dokumentiert in Anhang A). Die Null-Mutations-Scheinkontrolle in `A03` zeigte, dass endliches Trajektorien-Rauschen (`SD = 0,2130`) `94,7 %` der rohen Einzelgenerations-Assay-Varianz (`SD = 0,2189`) ausmacht; die varianz-entfaltete echte genetische Einzelgenerations-SD beträgt $\hat{\sigma}_{\text{gen}} = 0{,}0505$. In `A13` lagen $N_e h_d s_d = 4{,}932 \in [2{,}5;\; 6{,}0]$ und $n_0 = 10{,}6 \in [5;\; 20]$ genau im diploiden Zielbereich oberhalb des Gründerniveaus.

| Vorab-Prüfstufe | Kriterium / Messgröße | Gemessener Wert | Status |
| :--- | :--- | :--- | :---: |
| **G1 · Mendel 1:2:1** | Heterozygoten-Kreuzung `+/+ : +/0 : 0/0` ($N=4.000$) | `1010 : 1972 : 1018` ($\chi^2=0{,}816, p=0{,}665$) | Bestanden |
| **G2 · Homozygotie & Dominanz** | Max. Abweichung (`2n_hill`, `2n_linear`, `1n`); $\bar{h}_{\text{dom}}$ | `0,0` float32-Diff.; $\bar{h}_{\text{dom}} = 0{,}6605$ (`74% > 0,60`) | Bestanden |
| **G3/G4 · HWE & Kopplung** | Neutrales HWE $p$; $r_{\Delta=1}$, $r_{\Delta=15}$, $r_{\text{inter}}$ | $p=0{,}580$; $r = 0{,}0935;\; 0{,}6878;\; 0{,}4960$ | Bestanden |
| **G5/G6 · Heritabilität & DFE** | Eltern-Kind-Steigung $h^2$; Median $\lvert \Delta Y \rvert$ | $h^2 = 0{,}7276$ ($r=0{,}526$); Median `0,00022` | Bestanden |
| **G7 · $F_1$-Last-Gate** | Einzelgenerations-Kreuzung `E1` ($F_1$ minus Elternmittel) | **`-0,00259`** (nahezu null $F_1$-Last) | Bestanden |
| **G10 · Dominanzumkehr** | `W/E`-Heterozygoter: Motorgewicht Warm ($+1$) / Kalt ($-1$) | Warm-Allel dominiert (`+2,095`, $h=0{,}879$) / Kalt (`-2,095`, $h=0{,}879$) | Bestanden |
| **Stufe 2b · Kalibrierung** | Klonales $\bar{Y}_{\text{late}}$ (`A01` / `A03` / `A08` / `A13`, $G=5.760$) | `+0,1347` / `+0,1770` / `-0,0485` / `-0,1662` | Fixiert |
| **Stufe 2b · Power-Audit** | `10.000`-Lauf-Null-FWER; 1-Säulen-Verbundpower | $\text{FWER} = 0{,}0388 \le 0{,}05$; Power $= 81{,}45\,\%$ ($d_z=0{,}35$) | Fixiert |

**Präregistrierte Entscheidungslogik ($k = 100$ Holdout-Welten):** Der Primärendpunkt $\bar{Y}_{\text{late}}(w) = \frac{1}{24} \sum_{m=0}^{23} Y_{\text{CG}}(w, 5300 + 20m)$ mittelt den `8`-Episoden-Common-Garden-Nettoertrag über `24` Messpunkte des letzten `480`-Generationen-Fensters (`5.280–5.760`; ausgestorbene Welten `-1,00`, ergänzt durch Überlebenden-Sensitivitätsprüfungen). Da der wahre `E2`-Superzyklus `960` Generationen beträgt, deckt dieses Fenster einen halben Superzyklus ab und gewichtet die vier `E2`-Regime ungleich (`(-,+)`: `160`; `(+,+)`: `80`; `(+,-)`: `80`; `(-,-)`: `160` Generationen). Die globale Fehlerrate wird streng bei $\alpha_{\text{FWER}} \le 0{,}05$ kontrolliert: Holm–Bonferroni über die drei Berger-Intersection-Union-Säulen $\{P_1, P_2, P_3\}$ zu $\alpha_+ = 0{,}025$ (einseitige gepaarte Wilcoxon-Tests) sowie Holm–Bonferroni über die vier Schadenstests $\{D_0, D_1, D_2, D_3\}$ (inkl. `E0`) zu $\alpha_- = 0{,}025$.

---

## 3. Ergebnisse

Alle `13` eingefrorenen Dateien stimmten während des gesamten Stufe-4-Laufs (`8,59` `NVIDIA A100-80GB`-GPU-Stunden) bit-identisch mit `SHA256SUMS.txt` (`10.5281/zenodo.25094650`) überein. Über überlebende Welten korrelierte der Arena-Nettoertrag durchgehend streng positiv mit $\bar{Y}_{\text{late}}$ ($r \in [0{,}9986;\; 1{,}0000]$). Tabelle 3 fasst alle `16` Holdout-Arme zusammen; Tabelle 4 zeigt die vollständige Hypothesenprüfung.

| Arm | Regime | Genetik & Fortpflanzung | $\bar{Y}_0$ ($G=0$) | $\bar{Y}_{\text{late}} \pm \text{SD}$ | $\bar{N}_{\text{end}}$ | Ausgest. | $\bar{N}_e$ | $\bar{p}_{\text{sex}}$ | $\bar{k}_{\min}$ | Meselson-Div. |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A01` | `E0` | `2n` Koop.-Hill, Apomixis | `-0,2937` | `+0,1127 ± 0,1008` | `1024,0` | `0/100` | `643,3` | `0,0000` | `0,00` | `0,7795` |
| `A02` | `E0` | `2n` Koop.-Hill, Sexuell | `-0,2937` | `+0,1121 ± 0,1208` | `1024,0` | `0/100` | `540,6` | `1,0000` | `0,00` | `0,3309` |
| `A03` | `E1` | `2n` Koop.-Hill, Apomixis | `-0,3438` | `+0,1443 ± 0,3090` | `974,4` | `0/100` | `605,6` | `0,0000` | `0,00` | `0,8066` |
| `A04` | `E1` | `2n` Koop.-Hill, Sexuell ($P_1$) | `-0,3439` | `+0,0822 ± 0,3043` | `973,2` | `0/100` | `436,3` | `1,0000` | `0,00` | `0,3586` |
| `A05` | `E1` | `2n` Koop.-Hill, Freier Shuffle | `-0,3435` | `-0,0095 ± 0,1850` | `976,1` | `0/100` | `440,1` | `1,0000` | `0,00` | `0,4475` |
| `A06` | `E1` | `1n` Haploid, Klonal | `-0,3437` | `+0,1718 ± 0,3006` | `978,0` | `0/100` | `607,7` | `0,0000` | `0,00` | `0,0000` |
| `A07` | `E1` | `2n` Linear ($h_{\text{dom}}=0{,}5$), Sexuell | `-0,3437` | `+0,0651 ± 0,2502` | `959,9` | `0/100` | `423,1` | `1,0000` | `0,00` | `0,3645` |
| `A08` | `E2` | `2n` Koop.-Hill, Apomixis | `-0,3436` | `-0,0261 ± 0,1341` | `932,8` | `0/100` | `580,0` | `0,0000` | `0,00` | `0,8223` |
| `A09` | `E2` | `2n` Koop.-Hill, Sexuell ($P_2$) | `-0,3433` | `-0,0430 ± 0,1353` | `911,2` | `0/100` | `370,1` | `1,0000` | `0,00` | `0,3472` |
| `A10` | `E0` | `2n` Koop.-Hill, Modifier | `-0,2937` | `+0,1441 ± 0,0703` | `1024,0` | `0/100` | `540,2` | `0,0012` | `0,00` | `0,7701` |
| `A11` | `E2` | `1n` Haploid, Klonal | `-0,3434` | `+0,0202 ± 0,1441` | `948,6` | `0/100` | `592,6` | `0,0000` | `0,00` | `0,0000` |
| `A12` | `E2` | `2n` Linear ($h_{\text{dom}}=0{,}5$), Sexuell | `-0,3436` | `-0,0546 ± 0,1132` | `894,1` | `0/100` | `353,3` | `1,0000` | `0,00` | `0,3532` |
| `A13` | `E1-Load` | `2n` Koop.-Hill, Apomixis | `-0,3433` | `-0,1413 ± 0,1855` | `845,5` | `2/100` | `515,1` | `0,0000` | **`22,08`** | `0,7840` |
| `A14` | `E1-Load` | **`2n` Koop.-Hill, Sexuell ($P_3$)** | `-0,3436` | **`-0,0145 ± 0,1784`** | **`948,7`** | **`0/100`** | `403,1` | `1,0000` | **`0,00`** | `0,3557` |
| `A15` | `E2` | `2n` Koop.-Hill, Modifier | `-0,3435` | `-0,0210 ± 0,1137` | `926,3` | `0/100` | `375,2` | `0,0016` | `0,00` | `0,7448` |
| `A16` | `E2` | `2n` Koop.-Hill, 2×-Kosten | `-0,3428` | `-0,4293 ± 0,4639` | `191,4` | `39/100` | `78,3` | `1,0000` | `0,00` | `0,1312` |

![Abbildung 2: Evolutionsverläufe über 5.760 Generationen und meiotische Reinigung irreversibler Mutationslast über k = 100 Holdout-Welten.](figures/fig1_trajectories_and_purging_de.svg)

### 3.1 Präregistriertes Gesamturteil: `Zeile 2 (CONFIRMED_REGIME_SPECIFIC)`

1. **Statische Neutralität in `E0` (`D0` und `S1` TOST):** In `E0` konvergierten `2n` Sexuell (`A02`: $+0{,}1121 \pm 0{,}1208$) und `2n` Apomixis (`A01`: $+0{,}1127 \pm 0{,}1008$) zu praktisch identischen Mittelwerten ($\Delta\bar{Y}_{\text{late}} = -0{,}0006$, 95-%-KI `[-0,0327; +0,0320]`, $d_z = -0{,}0035$, `60:40` Siege; Abbildung 2A), ohne einseitigen Schaden ($D_0$: $p_{\text{Holm}} = 1{,}00$). Die Äquivalenz innerhalb $\pm 0{,}02425$ ($\approx 0{,}15\,\text{SD}$ der Holdout-Differenzen) hängt am Test: Der präregistrierte Wilcoxon-TOST (Pseudomedian) bestand knapp ($p_{\text{low}} = 0{,}0047$, $p_{\text{high}} = 0{,}0463$, $p_{\text{TOST}} = 0{,}0463$), der parametrische gepaarte $t$-TOST hingegen nicht ($p_{\text{TOST}} = 0{,}0740$, 90-%-KI `[-0,0275; +0,0264]`). Während apomiktische Homologe nach dem Meselson-Effekt (Welch & Meselson, 2000) stark divergierten (`0,7795`), hielt Meiose die Homologe kohärent (`0,3309`).
2. **Bestätigung von Primärsäule $P_3$ (`A14` gegen `A13`):** Unter irreversibler, partiell rezessiver Mutationslast (`E1-Load`) übertraf Meiose (`A14`: $-0{,}0145 \pm 0{,}1784$, `0/100` Aussterben) die Apomixis (`A13`: $-0{,}1413 \pm 0{,}1855$, `2/100` Aussterben) um $\Delta\bar{Y}_{\text{late}} = +0{,}1269$ (95-%-KI `[+0,0811; +0,1733]`, $d_z = +0{,}5289$, `73:27` Weltensiege, $p_{\text{raw}} = 9{,}67 \times 10^{-8}$, **$p_{\text{Holm}} = 2{,}90 \times 10^{-7}$**; Abbildung 2B). Beide Arme lagen hochsignifikant über ihrem $G=0$-Gründerniveau (`A14`: `100/100` Welten, $p = 1{,}95 \times 10^{-18}$; `A13`: `95/100`, $p = 2{,}47 \times 10^{-14}$), und auch in den `98` beidseitig überlebenden Welten blieb der Effekt bestehen ($+0{,}1111$, $d_z = +0{,}5170$, $p = 5{,}38 \times 10^{-7}$). Während Apomixis im Mittel `22,08` irreversible Defekte in der besten Linie jeder Welt anhäufte, hielt Meiose `k_min = 0,00` in **allen `100/100` Welten** — eine empirische Validierung, dass klassische Reinigung unter partiell rezessiver Last ($h_d = 0{,}25$) und Schwellenselektion direkt auf neuronale Steuerungsfitness durchschlägt.
3. **Keine Bestätigung von $P_1$ und $P_2$ unter obligater 100-%-Meiose (`0/4` signifikante Schäden):** In statischem `E1` lag obligat Sexuell `A04` ($+0{,}0822$) hinter `A03` ($+0{,}1443$; $\Delta = -0{,}0621$, $d_z = -0{,}1750$; $D_1$ $p_{\text{Holm}} = 0{,}0504 > 0{,}025$ n.s.). In zyklischem `E2` bestanden keine signifikanten Unterschiede zwischen `A09` ($-0{,}0430$) und `A08` ($-0{,}0261$; $\Delta = -0{,}0169$, `48:52` Siege, $D_2$ $p_{\text{Holm}} = 0{,}599$). Damit ergibt sich eindeutig **Zeile 2 (`CONFIRMED_REGIME_SPECIFIC`)**.

| Familie & Kontrast | Vergleich ($k=100$ Welten) | $\Delta\bar{Y}_{\text{late}}$ `[95-%-KI]` | $d_z$ | Siege (`X:Y`) | $p_{\text{raw}}$ | $p_{\text{Holm}}$ / Gate | Urteil |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primär $P_3$** ($\alpha_+=0{,}025$) | `A14 − A13` (`E1-Load` IUT) | **`+0,1269 [+0,0811; +0,1733]`** | **`+0,5289`** | **`73 : 27`** | `9,67e-8` | **`2,90e-7`** | **Bestätigt** |
| **Primär $P_2$** ($\alpha_+=0{,}025$) | `A09 − A08` & DiD (`E2` IUT) | `-0,0169 [-0,0518; +0,0184]` | `-0,0962` | `48 : 52` | `0,8002` | `1,0000` | Nicht bestätigt |
| **Primär $P_1$** ($\alpha_+=0{,}025$) | `A04 − A03` & DiD (`E1` IUT) | `-0,0621 [-0,1296; +0,0050]` | `-0,1750` | `38 : 62` | `0,9874` | `1,0000` | Nicht bestätigt |
| **Schaden $D_0$** ($\alpha_-=0{,}025$) | `A02 < A01` (`E0`) | `-0,0006 [-0,0327; +0,0320]` | `-0,0035` | `60 : 40` | `0,7286` | `1,0000` | Kein Schaden |
| **Schaden $D_1$** ($\alpha_-=0{,}025$) | `A04 < A03` (`E1`) | `-0,0621 [-0,1296; +0,0050]` | `-0,1750` | `38 : 62` | `0,0126` | `0,0504` | Kein sig. Schaden |
| **Schaden $D_2$ / $D_3$** | `A09 < A08` / `A14 < A13` | `-0,0169` / `+0,1269` | `-0,096` / `+0,529` | `48:52` / `73:27` | `0,1998` / `1,00` | `0,5994` / `1,00` | Kein Schaden |
| **Sekundär `S1` TOST** | `A02 − A01` in $\pm 0{,}02425$ | `-0,0006 [-0,0327; +0,0320]` | `-0,0035` | `60 : 40` | `0,0463` | W `0,0463` / t `0,0740` | Knapp äquiv. |
| **Sekundär `S2`** ($\alpha=0{,}05$) | `A04 − A05` (Kopplung vs. Shuffle) | **`+0,0917 [+0,0382; +0,1469]`** | **`+0,3253`** | **`62 : 38`** | `0,00284` | **`0,0142`** | **Signifikant** |
| **Sekundär `S3` / `S4`** | `A04 − A07` / `A09 − A12` | `+0,0171` / `+0,0117` | `+0,062` / `+0,080` | `46:54` / `52:48` | `0,675` / `0,604` | `1,00` / `1,00` | Null |
| **Sekundär `S5a` / `S5b`** | `A04 − A06` / `A09 − A11` | `-0,0896` / `-0,0632` | `-0,244` / `-0,387` | `33:67` / `30:70` | `0,00318` / `2,31e-5` | **`0,0142` / `1,39e-4`** | **`1n` höher** |
| **Sekundär `S6`** ($\alpha=0{,}05$) | `p_sex(A15) − p_sex(A10)` | `+0,00039 [-0,00020; +0,00112]` | `+0,1165` | `55 : 44` | `0,3848` | `1,0000` | Beide $\to 0{,}14\,\%$ |
| **Sekundär `S7`** ($\alpha=0{,}05$) | `A16 − A08` (2×-Kosten in `E2`) | **`-0,4032 [-0,5004; -0,3087]`** | **`-0,8189`** | `29 : 71` | `8,76e-10` | **`6,13e-9`** | **Kostenkollaps** |

![Abbildung 3: Gepaarte Effektstärken (95-%-Bootstrap-KI) und Vier-Regime-Speichertest in E2 bei G = 5.760.](figures/fig2_contrasts_and_mechanisms_de.svg)

### 3.2 Sekundäre Kausal-Diagnosen: Kopplung, latentes Gedächtnis, Ploidie und fakultative Sexualität

* **Chromosomenkopplung schützt Regulatorgruppen (`S2`):** Echte Meiose auf vier Chromosomen (`A04`: $+0{,}0822$) übertrifft das freie Loci-Mischen (`A05`: $-0{,}0095$) signifikant um $+0{,}0917$ ($p_{\text{Holm}} = 0{,}0142$; Abbildung 3A).
* **Ploidie-Effekt, Mutationskonvention und latentes Gedächtnis (`P2`, `S5a/b`):** In beiden lastfreien Umwelten übertrafen `1n`-Haploide die `2n`-sexuellen Arme signifikant — in `E1` (`A06`: $+0{,}1718$ vs. `A04`: $+0{,}0822$; `S5a`: $-0{,}0896$, $p_{\text{Holm}} = 0{,}0142$) wie in `E2` (`A11`: $+0{,}0202$ vs. `A09`: $-0{,}0430$; `S5b`: $-0{,}0632$, $p_{\text{Holm}} = 1{,}39 \times 10^{-4}$). Da in `E1` kein Umweltsignal anliegt ($m_{\text{env}} = 0$), ist die plausibelste gemeinsame Ursache die pro-Allel-Mutationskonvention ($U_{1n} = \frac{1}{2} U_{2n}$ bei hohem $U_{2n} \approx 3{,}07$). In `E2` erlaubte $m_{\text{env}}$ zusätzlich cis-regulatorisches Umschalten auf einem Chromosom. Im Vier-Regime-Assay bei $G = 5.760$ (Abbildung 3B) bewahrte `A09` in allen drei inaktiven Gegen-Regimen höhere mittlere Fitness als `A08` (`R_pp`: $-0{,}0764$ vs. $-0{,}1904$; `R_pm`: $-0{,}0417$ vs. $-0{,}1512$; `R_mp`: $-0{,}0642$ vs. $-0{,}1413$), wobei diese Momentaufnahme die ungleiche `160:80:80:160`-Gewichtung der letzten `480` Generationen widerspiegelt.
* **Übertragungskosten der Meiose treiben Modifier-Kollaps (`S6`):** Da $p_{\text{sex}}$ von Elternteil $P_1$ gesteuert wird, gibt $P_1$ bei einer apomiktischen Geburt *beide* Modifier-Kopien (`2`) weiter, bei einer sexuellen Geburt nur `1` Kopie (die zweite stammt von $P_2$). Ein Allel für niedriges $p_{\text{sex}}$ besitzt dadurch einen intrinsischen 2:1-Übertragungsvorteil — die klassischen **Kosten der Meiose** (Williams, 1975; Maynard Smith, 1978) — unabhängig von der Fitness. Deshalb fiel $\bar{p}_{\text{sex}}$ in neutralem `E0` (`A10`: $0{,}00122$) ebenso stark wie in `E2` (`A15`: $0{,}00161$, $p_{\text{Holm}} = 1{,}00$). Eine saubere Prüfung der Rekombinationsrate erfordert stattdessen einen Modifier von $\lambda_{\text{cx}}$ unter obligater Sexualität.
* **Zweifache Männchen-Kosten (`S7`):** Ohne Mutationslast oder sozialen Beitrag der Männchen führte die halbierte Rekrutierungsrate in `A16` in `39/100` Welten zum Aussterben ($\Delta = -0{,}4032$, $p_{\text{Holm}} = 6{,}13 \times 10^{-9}$).

---

## 4. Diskussion und Limitationen

Im Zusammenspiel mit *Project Chiasma* (V4) liefert *Project Karyon* (V5) zwei klare Befunde: Erstens zeigt das positionshomologe diploide Entwicklungsgenom in `E0` praktisch keinen statischen Rekombinationsschaden (`-0,0006`, knapp äquivalent im Wilcoxon-TOST, nicht im $t$-TOST) — ein Befund, der mit der Vermeidung somatischer Schnittschäden vereinbar ist, wegen fehlenden Direktkodierungs-Arms in V5 jedoch keinen direkten kausalen Beweis gegen V4 darstellt — und bestätigt eine hochwirksame meiotische Reinigung irreversibler, partiell rezessiver Mutationslast ($+0{,}1269$, $p_{\text{Holm}} = 2{,}90 \times 10^{-7}$, $k_{\min} = 0{,}00$ über `5.760` Generationen). Zweitens erzeugt obligate 100-%-Meiose in isolierten Einzelgänger-Umwelten ohne gerichtete Defektlast (`E1`, `E2`) keinen Netto-Überschuss; zudem dominieren bei einem elterngesteuerten Sex-Modifier die 2:1-Übertragungskosten der Meiose.

**Limitationen:** (1) `E1-Load` modelliert partiell rezessive Defekte als metabolischen Energieabzug gekoppelt mit einer Überlebensschwelle $E_{\text{min}}$ (Validierung klassischer Populationsgenetik im neuronalen Substrat, kein neuer Mechanismus); (2) der wahre `E2`-Superzyklus beträgt $\operatorname{kgV}(320, 480) = 960$ Generationen (`6` Zyklen), sodass das `480`-Generationen-Messfenster die vier Regime ungleich (`160:80:80:160`) gewichtet; (3) die `E0`-Äquivalenzgrenze ($\pm 0{,}02425 \approx 0{,}15\,\text{SD}$) ist sehr eng (Wilcoxon-TOST $p = 0{,}0463$ vs. $t$-TOST $p = 0{,}0740$), die Pilot-Kalibrierungsspanne betrug `0,226` statt `≤ 0,10`, und klonale vs. sexuelle $N_e$-Formeln sind nicht direkt vergleichbar; (4) die pro-Allel-Mutationskonvention halbiert die Zygotenlast in `1n` gegenüber `2n` (`U_2n ≈ 3,07`), und $m_{\text{env}}$ erlaubte Einzelchromosom-Schaltung in `E2`; (5) fester Arbeitspunkt ohne Blickfeldverdeckung, Lebenszeit-Lernen und soziale Multi-Agenten-Koevolution (reserviert für V6); (6) Einzelautorschaft ohne externe Replikation.

---

## 5. Reproduzierbarkeit, KI-Offenlegung & Anhang A

Code, Rohdaten (`arm_A01.json`..`arm_A16.json`) und das CPU-Prüfskript (`tools/verify_v5_paper_results.py`, `< 2 s`) liegen unter Apache-2.0 / CC-BY-4.0 auf [https://github.com/Luminea-Research/karyon](https://github.com/Luminea-Research/karyon) und Zenodo Concept-DOI [`10.5281/zenodo.25094649`](https://doi.org/10.5281/zenodo.25094649). Große Sprachmodelle (Google Gemini, Anthropic Claude, OpenAI ChatGPT) unterstützten Vorab-Methodik-Audits, PyTorch/Modal-Implementierung und Manuskripterstellung; sämtliche Messwerte entstammen deterministischen Läufen gegen `SHA256SUMS.txt`. Literaturverzeichnis identisch zur englischen Hauptfassung.

**Anhang A — Dokumentierte Abweichungen, Erratum zur Präregistrierung und Ausführungsprotokoll (UTC, 11. Dezember 2026):**
Code und Primärendpunkt blieben nach der Präregistrierung (`10.5281/zenodo.25094650`) unverändert. Zwei transparente Punkte werden dokumentiert: (1) Die klonale Pilot-Spannweite in Stufe 2b lag bei `0,2255` (breiter als die ursprünglich geplanten `≤ 0,10`, da `E1`/`E2` unverändert blieben); (2) der Text der Präregistrierung beschrieb den gemeinsamen `E2`-Zyklus fälschlich als `480` Generationen (`kgV(160, 240)`), worauf das `480`-Generationen-Messfenster aufbaute — die tatsächliche Periode beträgt `960` Generationen, sodass das Fenster einen halben Zyklus abdeckt (Limitation 2). Post-hoc-$t$-TOST-Werte liegen in `results/holdout_v5/post_hoc_diagnostics.json`; die vollständige Commit-Historie liegt im GitHub-Repository. Stufe-1a-Gates (`12/12`, `28,5 s`): `13:47:12Z`; Stufe-2a-GPU-Benchmark (`L40S` vs. `A100-80GB`): `13:47:34Z–13:49:24Z`; Stufe-2b blinde Vollzeit-Kalibrierung (`5.760` Gen., Pilot `10.001..10.016`): `14:01:39Z–14:23:00Z`; Code-Freeze `14:24:06Z` & Zenodo-DOI `15:03:45Z`; Stufe-4-Holdout (`16` Arme in vier parallelen `4 × A100-80GB`-Wellen, Holdout `90.001..90.100`): Welle 1 `15:06:30Z–15:40:53Z`, Welle 2 `15:41:12Z–16:15:39Z`, Welle 3 `16:15:58Z–16:51:50Z`, Welle 4 `16:52:09Z–17:26:07Z` (Auswertung `17:26:09Z`, gesamt `8,59` GPU-Stunden).
