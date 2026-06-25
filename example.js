const { IntroScorer } = require('./scorer');
const scorer = new IntroScorer('./model/model_params.json');

const testMessages = [
  'Halo semua perkenalkan nama saya Budi dari Jakarta',
  'Hai aku member baru salam kenal semuanya',
  'Perkenalan nama gw Alex suka ngoding',
  'Halo perkenalkan saya Andi mohon bimbingannya',
  'Selamat pagi kakak kakak perkenalkan saya yoga new member',
  'Hai semuanya baru gabung nih nama saya Rina salam kenal ya',
  'Kenalkan saya Dian dari Bandung developer',
  'Hi, Binta dari Surabaya.',
  'Hai, nama saya Arif backend developer pake Go dan Docker',
  'Halo jenengku Andi kuliah nang UGM salam kenal ya',
  'Hi everyone I am Nisa from Malang studying computer science',
  'Hai kenalan yuk! Saya Eka :)',
  'Halo kakak perkenalkan saya Fajar anggota baru mohon bimbingannya',
  'Salam kenal saya Hendra dari komunitas sebelah baru join grup ini',
  'Hai nama saya Yohanes dari Jayapura mahasiswa IT',

  // Non-introductions
  'Ada yang tau error ini kenapa muncul terus',
  'Main yuk push rank bareng',
  'Makan siang dimana enaknya',
  'Kode error 500 terus gimana cara fix nya',
  'Thanks infonya gan sangat membantu',
  'Selamat datang, wah main ml juga',
  'ok',
  'mantap',
  'Gimana cara reset password GitHub ya lupa password',
  'Baru install VS Code tapi extension-nya gimana ya',
  'Game mobile apa yang lagi populer sekarang',
  'Menurut kalian bagusan React atau Vue',
  'Lagi stuck nih di bug ini udah 2 jam',
  'Makan bakso yuk lapar nih',
  'Andi dari Jakarta nih ada yang tau cafe enak gak',
  'Besok ada workshop jam 7 malem ya semuanya',
  'Wah kenalan dong!',
];

console.log('=== IntroScorer Demo ===\n');
for (const msg of testMessages) {
  const prob = scorer.getProbability(msg);
  const pred = scorer.isIntroduction(msg);
  const label = pred ? 'INTRO' : 'NOT INTRO';
  console.log(`${label}  (${(prob * 100).toFixed(1)}%)  ${msg}`);
}
