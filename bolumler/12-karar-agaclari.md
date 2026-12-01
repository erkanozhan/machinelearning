# 12. Karar Ağaçları

## 12.1 Temel Fikir

Karar ağacı, veriyi bir dizi **evet/hayır sorusuyla** parçalara ayıran, insanın düşünme biçimine çok yakın bir modeldir. Bir doktorun "Ateşi 38'in üstünde mi? → Evet → Öksürüğü var mı? → …" şeklinde ilerlemesi gibi.

<p align="center"><img src="../images/karar_agaci_hava.svg" alt="Hava durumu verisi için öğrenilmiş karar ağacı" width="700"></p>

- **Kök düğüm (root):** İlk soru (outlook).
- **İç düğüm:** Ara sorular (humidity, windy).
- **Dal (branch):** Bir sorunun olası cevabı (sunny, overcast, rainy).
- **Yaprak (leaf):** Sonuç / sınıf (yes, no).

Ağaç kökten yaprağa her yol bir **EĞER–İSE kuralıdır**: *"EĞER outlook = sunny VE humidity = high İSE play = no."* Bu yüzden karar ağaçları **açıklanabilir** modellerin başında gelir.

## 12.2 Hangi Soruyu Önce Sormalı? Saflık, Gini ve Entropi

Ağaç kurulurken her adımda aynı soru sorulur: *Elimizdeki özniteliklerden hangisi, veriyi sınıfları en iyi ayrışmış gruplara böler?* Bu soruyu cevaplayabilmek için önce bir grubun **ne kadar karışık** olduğunu bir sayıyla ölçmek gerekir. Bu bölümde önce bu ölçünün sezgisi verilir, ardından en yaygın iki ölçü (Gini ve entropi) tanıtılır. Son olarak hava durumu verisinde ağacın ilk iki düğümü bütün ara adımlarıyla hesaplanır.

### 12.2.1 Saflık: Bir Grup Ne Kadar Karışık?

Bir manavda dörder meyveli üç kasa bulunsun:

| Kasa | İçerik | Durum |
| :---: | :--- | :--- |
| A | 4 elma, 0 portakal | **Saf**: Kasadan ne çıkacağı kesin olarak bilinir. |
| B | 3 elma, 1 portakal | **Az karışık**: Büyük olasılıkla elma çıkar, ama kesin değildir. |
| C | 2 elma, 2 portakal | **En karışık**: İki meyvenin şansı eşittir; tahmin yazı tura kadar belirsizdir. |

Karar ağacı, A kasası gibi gruplar elde etmeye çalışır: Bir yaprağa düşen bütün örnekler aynı sınıftaysa o yaprağın vereceği karar kesindir. Hava durumu verisinde "elma" yerine *yes*, "portakal" yerine *no*, "kasa" yerine de bir grup gün düşünülebilir.

Karışıklığı ölçecek sayıdan iki şey beklenir:

- Saf grupta (A) **0** olmalıdır.
- Sınıflar eşit dağıldığında (C) **en büyük** değerini almalıdır.

Bu iki koşulu sağlayan en yaygın ölçüler **Gini safsızlığı** ve **entropidir**. İkisi de yalnızca sınıfların gruptaki **oranlarına** bakar. B kasasında elma oranı $3/4 = 0.75$, portakal oranı $1/4 = 0.25$'tir. Bir sınıfın oranı $p_i$ ile gösterilir.

### 12.2.2 Gini Safsızlığı: Rastgele Çekilen İki Örnek Farklı mı?

Kasadan gözü kapalı bir meyve alınır, cinsine bakılır ve meyve kasaya geri konur. Ardından ikinci bir meyve alınır. **Gini safsızlığı, bu iki meyvenin farklı cinsten çıkma olasılığıdır.** Kasa ne kadar karışıksa bu olasılık o kadar yüksektir.

B kasası (3 elma, 1 portakal) için adım adım:

1. İki meyvenin de elma çıkma olasılığı: $\tfrac{3}{4} \cdot \tfrac{3}{4} = \tfrac{9}{16}$
2. İki meyvenin de portakal çıkma olasılığı: $\tfrac{1}{4} \cdot \tfrac{1}{4} = \tfrac{1}{16}$
3. Aynı cinsten çıkma olasılığı: $\tfrac{9}{16} + \tfrac{1}{16} = \tfrac{10}{16}$
4. Farklı cinsten çıkma olasılığı, yani Gini: $1 - \tfrac{10}{16} = \tfrac{6}{16} = 0.375$

Bu dört adım tek bir formülde toplanır:

$$
Gini(S) = 1 - \sum_{i=1}^{c} p_i^2
$$

<p align="center"><img src="../images/formuller/38.png" alt="Açıklamalı formül: Gini safsızlığı" width="299"></p>

**Ne anlatıyor?** Bir sınıfın oranının karesi ($p_i^2$), iki çekişte de o sınıfın gelme olasılığıdır. Kareler toplanınca "iki örnek aynı sınıftan" olasılığı bulunur; bu toplam 1'den çıkarılınca "iki örnek farklı sınıftan" olasılığı kalır.

Üç kasa için:

| Kasa | Hesap | Gini |
| :---: | :--- | :---: |
| A (4 elma, 0 portakal) | $1 - (4/4)^2 - (0/4)^2 = 1 - 1 - 0$ | **0** |
| B (3 elma, 1 portakal) | $1 - (3/4)^2 - (1/4)^2 = 1 - 0.5625 - 0.0625$ | **0.375** |
| C (2 elma, 2 portakal) | $1 - (2/4)^2 - (2/4)^2 = 1 - 0.25 - 0.25$ | **0.5** |

İki sınıflı bir veride Gini en fazla 0.5 olur. $c$ sınıflı bir veride üst sınır $1 - 1/c$'dir (üç sınıflı Iris verisinde 0.667).

### 12.2.3 Entropi: Sınıfı Öğrenmek İçin Kaç Soru Gerekir?

Entropi karışıklığa başka bir açıdan bakar. Kasadan bir meyve çekilir; meyveyi görmeyen biri onun cinsini yalnızca **evet/hayır sorularıyla** öğrenmeye çalışır.

- A kasasında hiç soru gerekmez; meyvenin elma olduğu zaten bilinmektedir.
- C kasasında tek soru yeter: "Elma mı?"
- Dört farklı meyveden birer tane bulunan bir kasada iki soru gerekir: önce "Elma ya da armut mu?", ardından cevaba göre "Elma mı?" ya da "Portakal mı?". Sekiz eşit seçenek olduğunda üç soru gerekir.

Seçenek sayısı her ikiye katlandığında bir soru daha eklenir. "2'nin kaçıncı kuvveti bu sayıyı verir?" sorusunun cevabı **iki tabanında logaritmadır**: $\log_2 2 = 1$, $\log_2 4 = 2$, $\log_2 8 = 3$. Eşit olasılıklı 4 seçenekten her birinin olasılığı $p = 1/4$'tür ve gereken soru sayısı $-\log_2 \tfrac{1}{4} = 2$'dir. Genel olarak, olasılığı $p$ olan bir sonucu öğrenmenin bedeli $-\log_2 p$ sorudur. Bu değere o sonucun **sürprizi** de denir: Nadir sonuçlar daha çok şaşırtır ve daha çok bilgi taşır. Birimi **bit**'tir.

| Olasılık $p$ | 1 | 1/2 | 1/4 | 1/8 | 3/4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\log_2 p$ | 0 | −1 | −2 | −3 | −0.415 |
| Sürpriz $= -\log_2 p$ (bit) | 0 | 1 | 2 | 3 | 0.415 |

**Entropi, sürprizlerin olasılıklarla ağırlıklandırılmış ortalamasıdır.** Gruptan çekilen bir örneğin sınıfını öğrenmek için ortalama kaç evet/hayır sorusu gerektiğini gösterir. B kasası için:

1. Elma: $p = 0.75$, sürpriz $= -\log_2 0.75 = 0.415$ bit, ortalamaya katkısı $0.75 \cdot 0.415 = 0.311$
2. Portakal: $p = 0.25$, sürpriz $= -\log_2 0.25 = 2$ bit, ortalamaya katkısı $0.25 \cdot 2 = 0.500$
3. Entropi: $0.311 + 0.500 = 0.811$ bit

Ortalamanın bir sorudan az çıkması şaşırtıcı görünebilir; tek bir meyve için en az bir soru sormak gerekir. Ancak çok sayıda çekiş birlikte ele alındığında, sık görülen elmayı kısa, nadir görülen portakalı daha uzun soru dizileriyle belirleyen bir soru düzeni kurulabilir ve çekiş başına ortalama soru sayısı 0.811'e kadar indirilebilir. Entropi, ulaşılabilecek bu en küçük ortalamadır.

Bu hesap genel formülle şöyle yazılır:

$$
H(S) = -\sum_{i=1}^{c} p_i \log_2 p_i
$$

<p align="center"><img src="../images/formuller/36.png" alt="Açıklamalı formül: Entropi" width="474"></p>

**Ne anlatıyor?**

* $-\log_2 p_i$, $i$. sınıfın sürprizidir. $p_i$ 1'den küçük olduğu için $\log_2 p_i$ negatiftir; baştaki eksi işareti sonucu pozitife çevirir.
* Her sürpriz, o sınıfın oranı $p_i$ ile çarpılarak toplanır: Sık görülen sınıfın sürprizi küçük ama ağırlığı büyük, nadir sınıfın sürprizi büyük ama ağırlığı küçüktür.
* Hiç örneği olmayan sınıf ($p_i = 0$) ortalamaya katkı yapmaz; $0 \cdot \log_2 0 = 0$ kabul edilir.

| Sembol | Okunuşu | Anlamı |
| :---: | :--- | :--- |
| $H(S)$ | "ha es" | $S$ kümesinin entropisi (belirsizliği), birimi **bit** |
| $c$ | "ce" | Sınıf sayısı |
| $p_i$ | "pe i" | $S$ içindeki örneklerin $i$. sınıfa ait olma oranı |
| $\log_2$ | "iki tabanında logaritma" | |

Üç kasa için:

| Kasa | Hesap | Entropi (bit) |
| :---: | :--- | :---: |
| A (4 elma, 0 portakal) | $-1 \cdot \log_2 1 - 0 = -1 \cdot 0$ | **0** |
| B (3 elma, 1 portakal) | $-0.75 \cdot \log_2 0.75 - 0.25 \cdot \log_2 0.25 = 0.311 + 0.500$ | **0.811** |
| C (2 elma, 2 portakal) | $-0.5 \cdot \log_2 0.5 - 0.5 \cdot \log_2 0.5 = 0.5 + 0.5$ | **1** |

> [!TIP]
> **Hesap makinesinde $\log_2$:** Hesap makinelerinde genellikle yalnızca **ln** (doğal logaritma) ve **log** (10 tabanında logaritma) tuşları bulunur. Bu durumda $\log_2 x = \dfrac{\ln x}{\ln 2}$ ya da $\log_2 x = \dfrac{\log x}{\log 2}$ kullanılır. Örnek: $\log_2 0.75 = \dfrac{\ln 0.75}{\ln 2} = \dfrac{-0.28768}{0.69315} = -0.4150$. Excel'de `=LOG(0,75; 2)`, Python'da `math.log2(0.75)` aynı sonucu verir.

### 12.2.4 Gini ile Entropi Yan Yana

| Kasa | Gini | Entropi (bit) |
| :---: | :---: | :---: |
| A (4 elma, 0 portakal) | 0 | 0 |
| B (3 elma, 1 portakal) | 0.375 | 0.811 |
| C (2 elma, 2 portakal) | 0.5 | 1 |

<p align="center"><img src="../images/entropi_gini.svg" alt="Pozitif sınıf oranına göre entropi ve Gini safsızlığı eğrileri" width="580"></p>

- İki ölçü de saf grupta **0**, sınıfların yarı yarıya olduğu grupta **en büyük** değerini alır.
- Ölçekleri farklıdır: İki sınıflı veride Gini en fazla 0.5, entropi en fazla 1 bittir. $c$ sınıfta entropinin üst sınırı $\log_2 c$'dir (Iris'te $\log_2 3 \approx 1.585$ bit).
- Grupları **aynı sırayla** dizerler: Biri bir grubu daha karışık buluyorsa diğeri de çoğunlukla öyle bulur. Bu yüzden iki ölçü çoğu zaman ağaçta aynı soruyu seçer.
- Gini logaritma içermediği için biraz daha hızlı hesaplanır. scikit-learn varsayılan olarak Gini'yi (CART algoritması), WEKA'nın J48 algoritması entropiyi kullanır.

### 12.2.5 Bilgi Kazancı: Bir Soru Karışıklığı Ne Kadar Azaltır?

Bir öznitelik sorulduğunda veri, özniteliğin değerlerine göre dallara ayrılır. Sorunun ne kadar işe yaradığı, karışıklığın sorudan **önceki** ve **sonraki** hâli karşılaştırılarak ölçülür:

1. **Sorudan önce:** Düğümdeki bütün örneklerin entropisi, $H(S)$.
2. **Sorudan sonra:** Her dalın entropisi ayrı ayrı hesaplanır, sonra dalların **büyüklüklerine göre ağırlıklı ortalaması** alınır. 10 örnekli bir dal, 2 örnekli bir daldan daha çok söz sahibidir. Birden çok şubenin ortak not ortalaması hesaplanırken kalabalık şubenin ortalamasına daha fazla ağırlık verilmesi de aynı mantığa dayanır.
3. **Kazanç:** Önceki karışıklık eksi sonraki karışıklık.

```math
IG(S, A) = H(S) - \sum_{v \,\in\, \text{Değerler}(A)} \frac{\lvert S_v \rvert}{\lvert S \rvert}\, H(S_v)
```

<p align="center"><img src="../images/formuller/37.png" alt="Açıklamalı formül: Bilgi kazancı" width="527"></p>

**Ne anlatıyor?** $v \in \text{Değerler}(A)$, $A$ özniteliğinin alabildiği değerlerden birini gösterir: $A$ = outlook ise $v$ sırasıyla sunny, overcast ve rainy olur. Dikey çizgiler mutlak değer değil, **kümenin eleman sayısıdır**: $\lvert S \rvert = 14$, $\lvert S_{\text{sunny}} \rvert = 5$. Toplamın içindeki her terim "dalın payı × dalın entropisi"dir.

| Sembol | Okunuşu | Anlamı |
| :---: | :--- | :--- |
| $IG(S,A)$ | "ay ci es a" | $A$ ile bölünce kazanılan bilgi |
| $S_v$ | "es ve" | $S$'nin, $A$ özniteliği $v$ değerini alan alt kümesi |
| $\lvert S_v \rvert / \lvert S \rvert$ | — | Alt kümenin ağırlığı (oranı) |

Aynı hesap entropi yerine Gini ile yapıldığında **Gini kazancı** (Gini azalması) bulunur:

```math
\Delta Gini(S, A) = Gini(S) - \sum_{v \,\in\, \text{Değerler}(A)} \frac{\lvert S_v \rvert}{\lvert S \rvert}\, Gini(S_v)
```

Ağaç, her düğümde kazancı **en büyük** olan özniteliği seçer.

### 12.2.6 Elle Çözülmüş Örnek: Birinci Düğüm (Kök)

Veri, [Bölüm 11.3](11-naive-bayes.md)'te kullanılan 14 günlük hava durumu verisidir ([`data/weather.nominal.arff`](https://github.com/erkanozhan/machinelearning/blob/main/data/weather.nominal.arff)):

| Gün | outlook | temperature | humidity | windy | play |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | sunny | hot | high | FALSE | no |
| 2 | sunny | hot | high | TRUE | no |
| 3 | overcast | hot | high | FALSE | yes |
| 4 | rainy | mild | high | FALSE | yes |
| 5 | rainy | cool | normal | FALSE | yes |
| 6 | rainy | cool | normal | TRUE | no |
| 7 | overcast | cool | normal | TRUE | yes |
| 8 | sunny | mild | high | FALSE | no |
| 9 | sunny | cool | normal | FALSE | yes |
| 10 | rainy | mild | normal | FALSE | yes |
| 11 | sunny | mild | normal | TRUE | yes |
| 12 | overcast | mild | high | TRUE | yes |
| 13 | overcast | hot | normal | FALSE | yes |
| 14 | rainy | mild | high | TRUE | no |

Ara değerler dört basamağa yuvarlanmıştır; aynı hesap hesap makinesiyle yapıldığında son basamakta küçük farklar görülebilir.

**Adım 1 – Kökteki karışıklık.** 14 günün 9'unda tenis oynanmış (yes), 5'inde oynanmamıştır (no).

| Sınıf | $p_i$ | $\log_2 p_i$ | Sürpriz $-\log_2 p_i$ | $-p_i \log_2 p_i$ |
| :--- | :---: | :---: | :---: | :---: |
| yes | 9/14 = 0.6429 | −0.6374 | 0.6374 | 0.4098 |
| no | 5/14 = 0.3571 | −1.4854 | 1.4854 | 0.5305 |
| **Toplam** | | | | **0.9403** |

```math
\begin{aligned}
H(S) &= -\tfrac{9}{14}\log_2\tfrac{9}{14} - \tfrac{5}{14}\log_2\tfrac{5}{14} \\
     &= -(0.6429)(-0.6374) - (0.3571)(-1.4854) \\
     &= 0.4098 + 0.5305 = 0.9403 \text{ bit} \\[6pt]
Gini(S) &= 1 - \left(\tfrac{9}{14}\right)^2 - \left(\tfrac{5}{14}\right)^2 = 1 - \tfrac{81}{196} - \tfrac{25}{196} = \tfrac{90}{196} = 0.4592
\end{aligned}
```

"no" sınıfı daha nadir olduğu için sürprizi daha büyüktür (1.485 bit), ama ağırlığı (0.357) daha küçüktür. İki sınıflı veride entropinin en fazla 1, Gini'nin en fazla 0.5 olduğu düşünülürse kökteki karışıklık oldukça yüksektir.

**Adım 2 – outlook sorusu.** "Hava görünümü nedir?" sorusu 14 günü üç dala ayırır:

| Dal | Günler | yes | no | Toplam |
| :--- | :--- | :---: | :---: | :---: |
| sunny | 1, 2, 8, 9, 11 | 2 | 3 | 5 |
| overcast | 3, 7, 12, 13 | 4 | 0 | 4 |
| rainy | 4, 5, 6, 10, 14 | 3 | 2 | 5 |

Her dalın entropisi:

```math
\begin{aligned}
H(\text{sunny})    &= -\tfrac{2}{5}\log_2\tfrac{2}{5} - \tfrac{3}{5}\log_2\tfrac{3}{5} = -(0.4)(-1.3219) - (0.6)(-0.7370) \\
                   &= 0.5288 + 0.4422 = 0.9710 \\
H(\text{overcast}) &= -\tfrac{4}{4}\log_2\tfrac{4}{4} - 0 = -1 \cdot 0 = 0 \qquad \text{(saf dal)} \\
H(\text{rainy})    &= -\tfrac{3}{5}\log_2\tfrac{3}{5} - \tfrac{2}{5}\log_2\tfrac{2}{5} = 0.4422 + 0.5288 = 0.9710
\end{aligned}
```

Sorudan sonraki ağırlıklı entropi ve bilgi kazancı:

```math
\begin{aligned}
\text{Sorudan sonra} &= \tfrac{5}{14}(0.9710) + \tfrac{4}{14}(0) + \tfrac{5}{14}(0.9710) = 0.3468 + 0 + 0.3468 = 0.6936 \\
IG(S, \text{outlook}) &= 0.9403 - 0.6936 = 0.2467 \text{ bit}
\end{aligned}
```

Aynı adımlar Gini ile:

```math
\begin{aligned}
Gini(\text{sunny})    &= 1 - (0.4)^2 - (0.6)^2 = 1 - 0.16 - 0.36 = 0.48 \\
Gini(\text{overcast}) &= 1 - (1)^2 - (0)^2 = 0 \\
Gini(\text{rainy})    &= 1 - (0.6)^2 - (0.4)^2 = 0.48 \\
\text{Sorudan sonra}  &= \tfrac{5}{14}(0.48) + \tfrac{4}{14}(0) + \tfrac{5}{14}(0.48) = \tfrac{4.8}{14} = 0.3429 \\
\Delta Gini(S, \text{outlook}) &= 0.4592 - 0.3429 = 0.1163
\end{aligned}
```

**Adım 3 – Diğer öznitelikler.** Aynı işlem temperature, humidity ve windy için tekrarlanır.

*temperature:* hot (gün 1, 2, 3, 13), mild (gün 4, 8, 10, 11, 12, 14), cool (gün 5, 6, 7, 9)

```math
\begin{aligned}
H(\text{hot: 2 yes, 2 no})  &= -\tfrac{2}{4}\log_2\tfrac{2}{4} - \tfrac{2}{4}\log_2\tfrac{2}{4} = 0.5 + 0.5 = 1 \\
H(\text{mild: 4 yes, 2 no}) &= -\tfrac{4}{6}\log_2\tfrac{4}{6} - \tfrac{2}{6}\log_2\tfrac{2}{6} = 0.3900 + 0.5283 = 0.9183 \\
H(\text{cool: 3 yes, 1 no}) &= -\tfrac{3}{4}\log_2\tfrac{3}{4} - \tfrac{1}{4}\log_2\tfrac{1}{4} = 0.3113 + 0.5 = 0.8113 \\[6pt]
Gini(\text{hot: 2 yes, 2 no}) &= 1 - 0.25 - 0.25 = 0.5 \\
Gini(\text{mild: 4 yes, 2 no}) &= 1 - \tfrac{16}{36} - \tfrac{4}{36} = 0.4444 \\
Gini(\text{cool: 3 yes, 1 no}) &= 1 - \tfrac{9}{16} - \tfrac{1}{16} = 0.375 \\[6pt]
\text{Sorudan sonra (entropi)} &= \tfrac{4}{14}(1) + \tfrac{6}{14}(0.9183) + \tfrac{4}{14}(0.8113) = 0.2857 + 0.3936 + 0.2318 = 0.9111 \\
IG &= 0.9403 - 0.9111 = 0.0292 \\
\text{Sorudan sonra (Gini)} &= \tfrac{4}{14}(0.5) + \tfrac{6}{14}(0.4444) + \tfrac{4}{14}(0.375) = 0.1429 + 0.1905 + 0.1071 = 0.4405 \\
\Delta Gini &= 0.4592 - 0.4405 = 0.0187
\end{aligned}
```

*humidity:* high (gün 1, 2, 3, 4, 8, 12, 14), normal (gün 5, 6, 7, 9, 10, 11, 13)

```math
\begin{aligned}
H(\text{high: 3 yes, 4 no})   &= -\tfrac{3}{7}\log_2\tfrac{3}{7} - \tfrac{4}{7}\log_2\tfrac{4}{7} = 0.5239 + 0.4613 = 0.9852 \\
H(\text{normal: 6 yes, 1 no}) &= -\tfrac{6}{7}\log_2\tfrac{6}{7} - \tfrac{1}{7}\log_2\tfrac{1}{7} = 0.1906 + 0.4011 = 0.5917 \\[6pt]
Gini(\text{high: 3 yes, 4 no}) &= 1 - \tfrac{9}{49} - \tfrac{16}{49} = \tfrac{24}{49} = 0.4898 \\
Gini(\text{normal: 6 yes, 1 no}) &= 1 - \tfrac{36}{49} - \tfrac{1}{49} = \tfrac{12}{49} = 0.2449 \\[6pt]
\text{Sorudan sonra (entropi)} &= \tfrac{7}{14}(0.9852) + \tfrac{7}{14}(0.5917) = 0.4926 + 0.2959 = 0.7885 \\
IG &= 0.9403 - 0.7885 = 0.1518 \\
\text{Sorudan sonra (Gini)} &= \tfrac{7}{14} \cdot \tfrac{24}{49} + \tfrac{7}{14} \cdot \tfrac{12}{49} = \tfrac{18}{49} = 0.3673 \\
\Delta Gini &= \tfrac{90}{196} - \tfrac{72}{196} = \tfrac{18}{196} = 0.0918
\end{aligned}
```

*windy:* FALSE (gün 1, 3, 4, 5, 8, 9, 10, 13), TRUE (gün 2, 6, 7, 11, 12, 14)

```math
\begin{aligned}
H(\text{FALSE: 6 yes, 2 no}) &= -\tfrac{6}{8}\log_2\tfrac{6}{8} - \tfrac{2}{8}\log_2\tfrac{2}{8} = 0.3113 + 0.5 = 0.8113 \\
H(\text{TRUE: 3 yes, 3 no})  &= -\tfrac{3}{6}\log_2\tfrac{3}{6} - \tfrac{3}{6}\log_2\tfrac{3}{6} = 0.5 + 0.5 = 1 \\[6pt]
Gini(\text{FALSE: 6 yes, 2 no}) &= 1 - 0.5625 - 0.0625 = 0.375 \\
Gini(\text{TRUE: 3 yes, 3 no}) &= 1 - 0.25 - 0.25 = 0.5 \\[6pt]
\text{Sorudan sonra (entropi)} &= \tfrac{8}{14}(0.8113) + \tfrac{6}{14}(1) = 0.4636 + 0.4286 = 0.8922 \\
IG &= 0.9403 - 0.8922 = 0.0481 \\
\text{Sorudan sonra (Gini)} &= \tfrac{8}{14}(0.375) + \tfrac{6}{14}(0.5) = 0.2143 + 0.2143 = 0.4286 \\
\Delta Gini &= 0.4592 - 0.4286 = 0.0306
\end{aligned}
```

**Adım 4 – Karşılaştırma ve seçim.**

| Öznitelik | Sorudan sonra entropi | Bilgi kazancı | Sorudan sonra Gini | Gini kazancı | Kazanç oranı |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **outlook** | 0.6936 | **0.2467** | 0.3429 | **0.1163** | **0.156** |
| humidity | 0.7885 | 0.1518 | 0.3673 | 0.0918 | 0.152 |
| windy | 0.8922 | 0.0481 | 0.4286 | 0.0306 | 0.049 |
| temperature | 0.9111 | 0.0292 | 0.4405 | 0.0187 | 0.019 |

En büyük kazanç her iki ölçüde de **outlook**'tadır; ağacın **kökü** outlook olur. (Kazanç oranı aşağıdaki Derinleşme kutusunda açıklanmıştır; o da outlook'u seçer.) Bu sorudan sonra üç dalın durumu şöyledir:

```text
outlook = ?
├── sunny    → 5 gün (2 yes, 3 no) → karışık: yeni bir düğüm gerekir
├── overcast → 4 gün (4 yes, 0 no) → saf: YAPRAK = yes
└── rainy    → 5 gün (3 yes, 2 no) → karışık: yeni bir düğüm gerekir
```

overcast dalında karar kesindir; bu dal bir **yaprak** olur. Karışık kalan sunny ve rainy dallarında aynı işlem, yalnızca o dala düşen günlerle tekrarlanır.

### 12.2.7 Elle Çözülmüş Örnek: İkinci Düğüm (outlook = sunny Dalı)

Bu dalda yalnızca güneşli 5 gün vardır. outlook artık sorulmaz; bütün günlerde değeri zaten sunny'dir.

| Gün | temperature | humidity | windy | play |
| :---: | :--- | :--- | :---: | :---: |
| 1 | hot | high | FALSE | no |
| 2 | hot | high | TRUE | no |
| 8 | mild | high | FALSE | no |
| 9 | cool | normal | FALSE | yes |
| 11 | mild | normal | TRUE | yes |

**Adım 1 – Düğümdeki karışıklık.** 2 yes, 3 no. Bu değerler Adım 2'de hesaplanmıştı: $H = 0.9710$ bit, $Gini = 0.48$.

**Adım 2 – Kalan üç öznitelik.**

*temperature:* hot (gün 1, 2), mild (gün 8, 11), cool (gün 9)

```math
\begin{aligned}
H(\text{hot: 0 yes, 2 no})  &= 0 \;\; \text{(saf)} \\
H(\text{mild: 1 yes, 1 no}) &= -\tfrac{1}{2}\log_2\tfrac{1}{2} - \tfrac{1}{2}\log_2\tfrac{1}{2} = 0.5 + 0.5 = 1 \\
H(\text{cool: 1 yes, 0 no}) &= 0 \;\; \text{(saf)} \\[6pt]
Gini(\text{hot: 0 yes, 2 no}) &= 0 \\
Gini(\text{mild: 1 yes, 1 no}) &= 1 - 0.25 - 0.25 = 0.5 \\
Gini(\text{cool: 1 yes, 0 no}) &= 0 \\[6pt]
\text{Sorudan sonra (entropi)} &= \tfrac{2}{5}(0) + \tfrac{2}{5}(1) + \tfrac{1}{5}(0) = 0.4 \\
IG &= 0.9710 - 0.4000 = 0.5710 \\
\text{Sorudan sonra (Gini)} &= \tfrac{2}{5}(0) + \tfrac{2}{5}(0.5) + \tfrac{1}{5}(0) = 0.2 \\
\Delta Gini &= 0.48 - 0.20 = 0.28
\end{aligned}
```

*humidity:* high (gün 1, 2, 8), normal (gün 9, 11)

```math
\begin{aligned}
H(\text{high: 0 yes, 3 no})   &= 0 \;\; \text{(saf)} \\
H(\text{normal: 2 yes, 0 no}) &= 0 \;\; \text{(saf)} \\[6pt]
Gini(\text{high: 0 yes, 3 no}) &= 0 \\
Gini(\text{normal: 2 yes, 0 no}) &= 0 \\[6pt]
\text{Sorudan sonra (entropi)} &= \tfrac{3}{5}(0) + \tfrac{2}{5}(0) = 0 \\
IG &= 0.9710 - 0 = 0.9710 \\
\text{Sorudan sonra (Gini)} &= 0 \\
\Delta Gini &= 0.48 - 0 = 0.48
\end{aligned}
```

*windy:* FALSE (gün 1, 8, 9), TRUE (gün 2, 11)

```math
\begin{aligned}
H(\text{FALSE: 1 yes, 2 no}) &= -\tfrac{1}{3}\log_2\tfrac{1}{3} - \tfrac{2}{3}\log_2\tfrac{2}{3} = 0.5283 + 0.3900 = 0.9183 \\
H(\text{TRUE: 1 yes, 1 no})  &= 0.5 + 0.5 = 1 \\[6pt]
Gini(\text{FALSE: 1 yes, 2 no}) &= 1 - \tfrac{1}{9} - \tfrac{4}{9} = 0.4444 \\
Gini(\text{TRUE: 1 yes, 1 no}) &= 0.5 \\[6pt]
\text{Sorudan sonra (entropi)} &= \tfrac{3}{5}(0.9183) + \tfrac{2}{5}(1) = 0.5510 + 0.4000 = 0.9510 \\
IG &= 0.9710 - 0.9510 = 0.0200 \\
\text{Sorudan sonra (Gini)} &= \tfrac{3}{5}(0.4444) + \tfrac{2}{5}(0.5) = 0.2667 + 0.2000 = 0.4667 \\
\Delta Gini &= 0.48 - 0.4667 = 0.0133
\end{aligned}
```

**Adım 3 – Karşılaştırma ve seçim.**

| Öznitelik | Bilgi kazancı | Gini kazancı |
| :--- | :---: | :---: |
| **humidity** | **0.9710** | **0.48** |
| temperature | 0.5710 | 0.28 |
| windy | 0.0200 | 0.0133 |

Bir düğümde elde edilebilecek en büyük bilgi kazancı, o düğümün kendi entropisidir (burada 0.9710); çünkü dallardaki karışıklık sıfırın altına inemez. humidity bu sınıra ulaşır: İki dalı da saftır ve bu daldaki belirsizliği **tamamen** giderir. temperature da kazanç sağlar, ancak mild dalı karışık kalır. Bu nedenle ikinci düğümde **humidity** sorulur:

```text
outlook = ?
├── sunny    → humidity = ?
│              ├── high   → 3 gün (0 yes, 3 no) → YAPRAK = no
│              └── normal → 2 gün (2 yes, 0 no) → YAPRAK = yes
├── overcast → YAPRAK = yes
└── rainy    → 5 gün (3 yes, 2 no) → aynı işlem bu dalda tekrarlanır
```

Okunduğunda: *"EĞER outlook = sunny VE humidity = high İSE play = no."* Ağaç, düğümler saf olduğunda (veya bir durma kriteri sağlandığında) büyümeyi durdurur.

> [!IMPORTANT]
> **Soru:** rainy dalındaki 5 gün (4, 5, 6, 10, 14) için temperature, humidity ve windy özniteliklerinin bilgi kazancını ve Gini kazancını yukarıdaki adımlarla hesaplayın. Bu dalda hangi öznitelik sorulur?

<details>
<summary><b>Cevap</b></summary>

rainy dalında 3 yes, 2 no vardır; $H = 0.9710$, $Gini = 0.48$.

| Öznitelik | Dallar | Sorudan sonra entropi | Bilgi kazancı | Gini kazancı |
| :--- | :--- | :---: | :---: | :---: |
| temperature | mild (gün 4, 10, 14: 2 yes, 1 no), cool (gün 5, 6: 1 yes, 1 no) | 0.9510 | 0.0200 | 0.0133 |
| humidity | high (gün 4, 14: 1 yes, 1 no), normal (gün 5, 6, 10: 2 yes, 1 no) | 0.9510 | 0.0200 | 0.0133 |
| **windy** | FALSE (gün 4, 5, 10: 3 yes, 0 no), TRUE (gün 6, 14: 0 yes, 2 no) | 0 | **0.9710** | **0.48** |

windy'nin iki dalı da saftır; rainy dalında **windy** sorulur: FALSE → yes, TRUE → no. Böylece ağaç tamamlanır ve [Bölüm 12.1](12-karar-agaclari.md)'deki şekilde görülen ağaç elde edilir.

</details>

**Kod:** Entropi ve bilgi kazancını hiçbir kütüphane kullanmadan hesaplayan kod: [`codes/python/04_entropi_ve_naive_bayes_elle.py`](https://github.com/erkanozhan/machinelearning/blob/main/codes/python/04_entropi_ve_naive_bayes_elle.py)

<details>
<summary><b>Derinleşme (İleri Seviye): Kazanç oranı, ikili bölmeler ve sayısal öznitelikler</b></summary>

- **Kazanç Oranı (Gain Ratio):** Bilgi kazancı, çok sayıda farklı değeri olan özniteliklere (ör. müşteri numarası) haksız avantaj sağlar; her müşteri ayrı bir dal olur ve entropi sıfırlanır ama model hiçbir şey öğrenmemiştir. C4.5 algoritması (WEKA'da **J48**) bu yüzden kazancı bölmenin kendi entropisine böler:
  $GainRatio(S,A) = \frac{IG(S,A)}{SplitInfo(S,A)}$, $SplitInfo(S,A) = -\sum_v \frac{\lvert S_v\rvert}{\lvert S\rvert}\log_2\frac{\lvert S_v\rvert}{\lvert S\rvert}$

  outlook için dal oranları 5/14, 4/14 ve 5/14'tür: $SplitInfo = -2 \cdot \tfrac{5}{14}\log_2\tfrac{5}{14} - \tfrac{4}{14}\log_2\tfrac{4}{14} = 1.5774$ ve $GainRatio = 0.2467 / 1.5774 = 0.156$.
- **İkili bölmeler:** CART algoritması (scikit-learn) her düğümde veriyi yalnızca **iki** dala ayırır. outlook için örneğin "outlook = overcast mı?" sorusu denenir: evet dalı (4 yes, 0 no) için Gini 0, hayır dalı (5 yes, 5 no) için Gini 0.5'tir. Sorudan sonraki Gini $\tfrac{10}{14} \cdot 0.5 = 0.3571$, Gini kazancı $0.4592 - 0.3571 = 0.1021$ olur.
- **Sayısal öznitelikler:** Değerler sıralanır ve ardışık değerlerin ortasındaki eşikler denenir ("petal length ≤ 2.45?"). En yüksek kazancı veren eşik seçilir.
- **Algoritma ailesi:** ID3 (bilgi kazancı, yalnızca kategorik), C4.5/J48 (kazanç oranı, sayısal + eksik veri + budama), CART (Gini, ikili bölmeler, regresyon ağaçları da kurar).

</details>

## 12.3 Aşırı Öğrenme ve Budama (Pruning)

Sınırsız büyüyen bir ağaç, her eğitim örneği için ayrı bir yaprak oluşturup veriyi **ezberleyebilir** (eğitim doğruluğu %100, test doğruluğu düşük). Bunu önlemek için:
- **Ön budama (pre-pruning):** Ağacı erken durdur. Örneğin maksimum derinlik (`max_depth`), bir yapraktaki minimum örnek sayısı (WEKA: `minNumObj`, varsayılan 2).
- **Sonradan budama (post-pruning):** Ağacı tam büyüt, sonra genellemeye katkısı olmayan dalları kes. WEKA J48'de `confidenceFactor` (varsayılan 0.25; küçüldükçe budama artar), `unpruned=True` budamayı kapatır.

**Iris üzerinde öğrenilmiş ağaç** (scikit-learn, `criterion="entropy"`, `max_depth=3`, `random_state=42`; sınıf adları `class_names` parametresiyle yazdırılmıştır):

```text
|--- petal length (cm) <= 2.45            ← Tek soruyla tüm setosa'lar ayrıldı
|   |--- class: setosa
|--- petal length (cm) >  2.45
|   |--- petal width (cm) <= 1.75
|   |   |--- petal length (cm) <= 4.95
|   |   |   |--- class: versicolor
|   |   |--- petal length (cm) >  4.95
|   |   |   |--- class: virginica
|   |--- petal width (cm) >  1.75
|   |   |--- class: virginica
```

Gerçek çıktıda `petal width > 1.75` dalında bir bölme daha (`petal length <= 4.85`) bulunur; ancak iki yaprağı da virginica olduğu için karar değişmez ve burada gösterilmemiştir. Ağaç bu bölmeyi, yaprakların saflığını biraz artırdığı için yapmıştır.

Öznitelik önemleri: petal length 0.69, petal width 0.31, sepal ölçüleri **0**. Ağaç, sepal ölçülerini hiç kullanmadı. Bu durum [Bölüm 19](19-boyut-azaltma.md)'daki öznitelik seçimi sonuçlarıyla da tutarlıdır.

## 12.4 Avantajlar ve Dezavantajlar

| Avantajlar | Dezavantajlar |
| :--- | :--- |
| Yorumlanabilir (kurallar okunabilir) | Tek ağaç **kararsızdır**: veride küçük bir değişiklik bambaşka bir ağaç üretebilir (yüksek varyans) |
| Ölçekleme gerektirmez | Budanmazsa kolayca aşırı öğrenir |
| Sayısal ve kategorik veriyi birlikte işler | Eksenlere paralel (merdiven biçimli) sınırlar çizer; çapraz sınırları zor öğrenir |
| Öznitelik önemini doğrudan verir | Tek ağacın doğruluğu genellikle toplulukların gerisinde kalır |

Tek ağacın kararsızlığı, **Random Forest** ve **Gradient Boosting** gibi güçlü topluluk yöntemlerinin çıkış noktasıdır ([Bölüm 16](16-topluluk-ogrenmesi.md)).

**WEKA:** `trees → J48`. Sonucu görsel olarak görmek için Result list'te sağ tık → **Visualize tree**. **Python:** `DecisionTreeClassifier(criterion="entropy")`, kuralları yazdırmak için `export_text`.


## 12.5 Kısa Uygulama: Ağacı Görmek ve Budamanın Etkisi

**WEKA**
1. [`data/weather.nominal.arff`](https://github.com/erkanozhan/machinelearning/blob/main/data/weather.nominal.arff) → `trees → J48` → **Use training set** → **Start** → Result list'te sağ tık → **Visualize tree**. Ağacın, [şekildeki](12-karar-agaclari.md) ağaçla aynı olduğunu doğrulayın.
2. WEKA klasöründeki `data/diabetes.arff` → J48 → Cross-validation (10). Çıktıdaki `Number of Leaves`, `Size of the tree` ve doğruluk değerlerini not edin.
3. Aynı veride sırayla `unpruned = True`, sonra `minNumObj = 20` yapıp tekrar çalıştırın ve üç sonucu karşılaştırın.

**Python**

```python
from sklearn.datasets import load_breast_cancer                  # Meme kanseri verisi
from sklearn.model_selection import train_test_split             # Eğitim/test bölme
from sklearn.tree import DecisionTreeClassifier                  # Karar ağacı

X, y = load_breast_cancer(return_X_y=True)                       # 569 hasta, 30 öznitelik
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)   # %70 / %30
for d in [1, 2, 3, 5, 10, None]:                                # None: sınırsız derinlik
    a = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_tr, y_tr)   # d derinlikli ağaç
    print(f"max_depth={str(d):<4} eğitim={a.score(X_tr, y_tr):.3f} "         # Eğitim doğruluğu
          f"test={a.score(X_te, y_te):.3f} yaprak={a.get_n_leaves()}")       # Test doğruluğu, yaprak sayısı
```

| max_depth | 1 | 2 | 3 | 5 | 10 | sınırsız |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Eğitim | 0.932 | 0.942 | 0.980 | 0.997 | **1.000** | **1.000** |
| Test | 0.889 | 0.906 | 0.901 | **0.912** | 0.906 | 0.906 |

**Gözlem soruları**
- Eğitim doğruluğu 1.000'e ulaşırken test doğruluğu neden artmadı? Bu durumun adı nedir ([Bölüm 8.1](08-model-degerlendirme.md))?
- WEKA'da budamasız ağaç daha mı büyük oldu? Doğruluğu arttı mı?

### Ek Uygulama: Karar Ağacı Çapraz Bir Sınırı Nasıl Öğrenir?

Notlar verisinde gerçek karar sınırı **çapraz bir doğrudur** (0.4·vize + 0.6·final = 60). Karar ağacı ise yalnızca "vize ≤ a" veya "final ≤ b" gibi **eksenlere paralel** sorular sorabilir. Veri: [`data/notlar.arff`](https://github.com/erkanozhan/machinelearning/blob/main/data/notlar.arff) / [`data/notlar.csv`](https://github.com/erkanozhan/machinelearning/blob/main/data/notlar.csv)

**WEKA:** `notlar.arff` → `trees → J48` → Cross-validation (10) → **Start** → doğruluğu ve `Size of the tree` değerini not edin → Result list'te sağ tık → **Visualize tree**.

**Python**

```python
import pandas as pd                                            # Tablo işlemleri
from sklearn.tree import DecisionTreeClassifier, export_text   # Karar ağacı ve kurallarını yazdırma

VERI = "https://raw.githubusercontent.com/erkanozhan/machinelearning/main/data/"   # Veri klasörünün adresi
df = pd.read_csv(VERI + "notlar.csv")                          # 200 öğrenci
agac = DecisionTreeClassifier(max_depth=3, random_state=0).fit(df[["vize", "final"]], df["durum"])   # En fazla 3 seviye
print(export_text(agac, feature_names=["vize", "final"]))     # Öğrenilen EĞER-İSE kuralları
```

Ağacın ilk sorusu **final ≤ 61.5** oluyor. Ardından vize'ye göre bölmeler geliyor. Ağaç, çapraz sınırı **merdiven** biçiminde basamaklarla yaklaşık olarak çiziyor.

**Gözlem soruları**
- J48'in 10 katlı CV doğruluğunu, lojistik regresyonunkiyle ([Bölüm 7.4](07-lojistik-regresyon.md), %99) karşılaştırın. Hangi model bu veriye daha uygun? Neden?
- Ağaçta, iki yaprağı da aynı sınıfı veren bölmeler var (ör. `vize ≤ 62.5` ve `> 62.5`'in ikisi de `kaldi`). Bu bölmeler neden yapılmış olabilir? Budama ([Bölüm 12.3](12-karar-agaclari.md)) bunları ne yapar?

## 12.6 Özet: k-NN, Naive Bayes ve Karar Ağacı

| Özellik | k-NN | Naive Bayes | Karar Ağacı |
| :--- | :--- | :--- | :--- |
| Eğitim | Çok hızlı (yalnızca veriyi saklar) | Çok hızlı (sayım ve ortalama) | Hızlı |
| Tahmin | Yavaş (tüm eğitim verisine mesafe hesaplanır) | Çok hızlı | Çok hızlı |
| Ölçekleme gerekir mi? | **Evet** | Hayır | Hayır |
| Yorumlanabilirlik | Orta (komşular gösterilebilir) | Orta (olasılık tabloları okunabilir) | **Yüksek** (kurallar okunur) |
| Kategorik veri | Sayıya dönüştürülmelidir | Doğrudan işler | Doğrudan işler (WEKA J48); scikit-learn'de sayıya dönüştürülür |
| Temel hiperparametre | $k$, mesafe ölçüsü | Laplace düzeltmesi | Derinlik, budama (`confidenceFactor`) |
| Zayıf yanı | Gereksiz özniteliklere ve ölçeğe duyarlıdır | Bağımsızlık varsayımı | Kararsızdır, aşırı öğrenmeye yatkındır |

---

[← 11. Naive Bayes](11-naive-bayes.md) · [İçindekiler](../Ders_Notu.md) · [13. Destek Vektör Makineleri (SVM) →](13-destek-vektor-makineleri.md)
