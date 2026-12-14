// English practice paragraphs (≈B2 German) covering Nominativ, Akkusativ, Dativ and Genitiv.
// `hints` are hidden until requested so the learner can attempt the translation first.
export const PRACTICE_TEXTS = [
  {
    title: "1 · A New Flat",
    text:
      "Last month, my sister moved into a new flat in the centre of Berlin. The landlord, a friendly old man, gave her the keys on Monday. Because of the high rent, she shares the flat with a colleague. Every morning she takes the underground to the office of her company, and in the evening she helps the neighbour's children with their homework.",
    hints: [
      "moved into a new flat → in eine neue Wohnung (Wohin? in + Akk)",
      "in the centre → im Zentrum (Wo? in + Dat)",
      "gave her (Dat) the keys (Akk) → geben + Dat + Akk",
      "Because of the high rent → wegen + Gen (wegen der hohen Miete)",
      "with a colleague → mit + Dat",
      "the office of her company → Genitivattribut (das Büro ihrer Firma)",
      "helps the children → helfen + Dat; the neighbour's children → die Kinder des Nachbarn (Gen)",
    ],
  },
  {
    title: "2 · The Job Interview",
    text:
      "Yesterday I had an interview for a job at a large pharmaceutical company. The manager asked me many questions about my experience, and I explained the problems of my previous employer. Despite my nervousness, I answered every question calmly. At the end, the manager thanked me for my patience and promised to call me within a week.",
    hints: [
      "asked me (Dat) many questions (Akk) → mir viele Fragen stellen",
      "about my experience → über + Akk (über meine Erfahrung)",
      "the problems of my previous employer → Gen (die Probleme meines früheren Arbeitgebers)",
      "Despite my nervousness → trotz + Gen (trotz meiner Nervosität)",
      "thanked me → danken + Dat; for my patience → für + Akk",
      "promised (versprechen + Dat) to call me (Akk)",
      "within a week → innerhalb + Gen (innerhalb einer Woche)",
    ],
  },
  {
    title: "3 · At the Doctor's",
    text:
      "Because of a strong headache, Marta went to the doctor on Tuesday. The doctor examined her carefully and recommended a few days of rest. She should drink a lot of water and avoid the stress of the office. Afterwards she bought the medicine at the pharmacy next to the station and gave the receipt to her husband.",
    hints: [
      "Because of a strong headache → wegen + Gen (wegen starker Kopfschmerzen)",
      "went to the doctor → zum Arzt (zu + Dat)",
      "examined her → untersuchen + Akk; recommended her (Dat) a few days of rest (Akk)",
      "avoid the stress → vermeiden + Akk; the stress of the office → Gen (den Stress des Büros)",
      "at the pharmacy next to the station → in der Apotheke neben dem Bahnhof (neben + Dat, Wo?)",
      "gave the receipt (Akk) to her husband (Dat) → ihrem Mann den Beleg geben",
    ],
  },
  {
    title: "4 · Holiday Plans",
    text:
      "During the summer holidays, our family wants to travel to the south of Italy. My father has already booked a small hotel near the beach, and my mother is looking for a good restaurant for the evenings. Instead of the expensive plane, we will take the car because of the luggage. My brother is afraid of the long journey, but he doesn't want to stay at home.",
    hints: [
      "During the holidays → während + Gen (während der Sommerferien)",
      "the south of Italy → der Süden Italiens (Gen); travel to the south → in den Süden (Wohin? Akk)",
      "booked a small hotel → buchen + Akk; near the beach → in der Nähe des Strandes (Gen)",
      "looking for a restaurant → suchen + Akk (ein gutes Restaurant); for the evenings → für + Akk",
      "Instead of the plane → statt + Gen (statt des teuren Flugzeugs)",
      "because of the luggage → wegen + Gen",
      "afraid of the journey → Angst haben vor + Dat (vor der langen Reise)",
    ],
  },
  {
    title: "5 · Noisy Neighbours",
    text:
      "The old man from the second floor often complains about the noise of the students. Yesterday he knocked on their door and asked them politely to be quiet. The students apologised to him and promised to turn down the music. Since then, he greets them with a smile whenever he meets them in the stairwell.",
    hints: [
      "complains about the noise → sich beschweren über + Akk; the noise of the students → Gen (den Lärm der Studenten)",
      "from the second floor → aus dem zweiten Stock (aus + Dat)",
      "knocked on their door → an ihre Tür klopfen (an + Akk)",
      "asked them (Akk) to be quiet → bitten + Akk + um Ruhe (um + Akk)",
      "apologised to him → sich bei ihm entschuldigen (bei + Dat)",
      "greets them → grüßen + Akk; with a smile → mit + Dat",
      "in the stairwell → im Treppenhaus (in + Dat, Wo?)",
    ],
  },
  {
    title: "6 · Cycling in the City",
    text:
      "In recent years, the number of cyclists in our city has risen considerably. The mayor supports this development and wants to build new cycle paths along the river. Critics doubt the usefulness of the project because of its high costs. Nevertheless, most inhabitants believe that the plan will improve the quality of life of the whole city.",
    hints: [
      "the number of cyclists → die Zahl der Radfahrer (Gen Plural)",
      "supports this development → unterstützen + Akk",
      "build new cycle paths → bauen + Akk; along the river → entlang des Flusses (Gen) / den Fluss entlang (Akk)",
      "doubt the usefulness of the project → zweifeln an + Dat (am Nutzen des Projekts, Gen)",
      "because of its high costs → wegen + Gen (wegen seiner hohen Kosten)",
      "the quality of life of the whole city → die Lebensqualität der ganzen Stadt (Gen)",
    ],
  },
  {
    title: "7 · A Birthday Party",
    text:
      "On Saturday, Lena invited her friends to her birthday party. Her best friend brought her a book about the history of Vienna, and her grandparents sent her a letter with some money. In the evening, they danced in the garden of her parents until midnight. Lena thanked everyone for the wonderful presents and promised her guests a bigger party next year.",
    hints: [
      "invited her friends (Akk) to her party → einladen + Akk, zu + Dat (zu ihrer Geburtstagsfeier)",
      "brought her (Dat) a book (Akk) → ihr ein Buch mitbringen/bringen",
      "about the history of Vienna → über + Akk; die Geschichte Wiens (Gen)",
      "sent her (Dat) a letter (Akk) with some money → mit + Dat (mit etwas Geld)",
      "in the garden of her parents → im Garten ihrer Eltern (in + Dat, Gen)",
      "thanked everyone (Dat) for the presents (Akk) → allen für die Geschenke danken",
      "promised her guests (Dat) a bigger party (Akk) → versprechen + Dat + Akk",
    ],
  },
  {
    title: "8 · University Life",
    text:
      "My cousin studies medicine at a famous university in Munich. Because of the many exams, he rarely has time for his hobbies. In the library he usually sits next to a girl from Spain, who explains difficult terms to him. After the lectures, they discuss the contents of the seminar over a cup of coffee, and he is grateful to her for her help.",
    hints: [
      "studies medicine → Medizin studieren (Akk); at a university → an einer Universität (an + Dat)",
      "Because of the many exams → wegen + Gen (wegen der vielen Prüfungen)",
      "time for his hobbies → Zeit für + Akk",
      "next to a girl from Spain → neben einem Mädchen aus Spanien (neben + Dat, aus + Dat)",
      "explains difficult terms (Akk) to him (Dat) → ihm schwierige Begriffe erklären",
      "After the lectures → nach + Dat; the contents of the seminar → Gen (den Inhalt des Seminars)",
      "grateful to her (Dat) for her help (Akk) → ihr dankbar für ihre Hilfe",
    ],
  },
  {
    title: "9 · The Lost Wallet",
    text:
      "On the way home, Tom noticed that he had lost his wallet. He remembered the bakery where he had bought bread, so he ran back and asked the saleswoman for help. Fortunately, an honest customer had found the wallet under a table and handed it to the staff. Tom gave the customer a reward and thanked him warmly for his honesty.",
    hints: [
      "On the way home → auf dem Heimweg (auf + Dat)",
      "lost his wallet → seine Geldbörse (Akk) verlieren",
      "remembered the bakery → sich erinnern an + Akk",
      "asked the saleswoman (Akk) for help → bitten + Akk + um + Akk",
      "an honest customer (Nom); found the wallet under a table → unter einem Tisch (unter + Dat, Wo?)",
      "handed it to the staff → dem Personal (Dat) geben/übergeben",
      "gave the customer (Dat) a reward (Akk); thanked him (Dat) for his honesty (Akk)",
    ],
  },
  {
    title: "10 · Work-Life Balance",
    text:
      "Many employees complain about the pressure of modern working life. In my opinion, the company should offer its workers more flexible working hours. During the pandemic, many people discovered the advantages of working from home and no longer wanted to return to the office. However, the lack of personal contact is a problem for the team, and the boss has to find a solution for it.",
    hints: [
      "complain about the pressure → sich beschweren über + Akk; of modern working life → Gen (des modernen Arbeitslebens)",
      "In my opinion → meiner Meinung nach (Dat, nachgestellt)",
      "offer its workers (Dat) more flexible working hours (Akk) → anbieten + Dat + Akk",
      "During the pandemic → während + Gen (während der Pandemie)",
      "the advantages of working from home → die Vorteile der Heimarbeit (Gen)",
      "the lack of personal contact → der Mangel an + Dat (an persönlichem Kontakt)",
      "a problem for the team → für + Akk; has to find a solution (Akk) → eine Lösung finden",
    ],
  },
];
