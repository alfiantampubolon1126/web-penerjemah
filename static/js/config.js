// js/config.js — Konfigurasi model, preset kalimat, dan kamus pratinjau lokal
export const ENGINES = {
  pretrained: {
    id: 'pretrained',
    label: 'Pre-trained OPUS-MT',
    meta: (dir) => (dir === 'en-id' ? 'Helsinki-NLP/opus-mt-en-id' : 'Helsinki-NLP/opus-mt-id-en'),
  },
  bilstm: {
    id: 'bilstm',
    label: 'BiLSTM + Attention',
    meta: () => 'BiLSTM (2×256) + Bahdanau Attention',
  },
};

export const PRESETS = [
  { label: 'I read a book…', text: 'I read a book every morning' },
  { label: 'She reads a book…', text: 'She reads a book and we drink clean water' },
  { label: 'He is not afraid…', text: 'He is not afraid of failure' },
  { label: 'Deep learning…', text: 'Deep learning models require parallel datasets' },
];

export const PHRASE_EN_ID = {
  'machine translation helps global communication and learning.': 'Penerjemahan mesin membantu komunikasi global dan pembelajaran.',
  'machine translation helps global communication': 'Penerjemahan mesin membantu komunikasi global',
  'i read a book every morning': 'Saya membaca buku setiap pagi',
  'i read a book': 'Saya membaca buku',
  'she reads a book and we drink clean water': 'Dia membaca buku dan kami minum air bersih',
  'she reads a book': 'Dia membaca buku',
  'we drink clean water': 'Kami minum air bersih',
  'we drink water': 'Kami minum air',
  'he is not afraid of failure': 'Dia tidak takut akan kegagalan',
  'deep learning models require parallel datasets': 'Model pembelajaran mendalam memerlukan dataset paralel',
  'you cook rice': 'Kamu memasak nasi',
  'i never smoke': 'Saya tidak pernah merokok',
  'good morning how are you today': 'Selamat pagi, apa kabar Anda hari ini',
  'thank you very much for your help': 'Terima kasih banyak atas bantuan Anda',
};

export const WORD_EN_ID = {
  i: 'saya', you: 'kamu', we: 'kami', they: 'mereka', he: 'dia', she: 'dia',
  read: 'membaca', reads: 'membaca', book: 'buku', every: 'setiap', morning: 'pagi',
  drink: 'minum', clean: 'bersih', water: 'air', and: 'dan', is: 'adalah', not: 'tidak',
  afraid: 'takut', of: 'akan', failure: 'kegagalan', deep: 'mendalam', learning: 'pembelajaran',
  models: 'model', model: 'model', require: 'memerlukan', parallel: 'paralel', datasets: 'dataset',
  machine: 'mesin', translation: 'penerjemahan', helps: 'membantu', global: 'global',
  communication: 'komunikasi', the: '', a: '', an: '', cook: 'memasak', rice: 'nasi',
  never: 'tidak pernah', smoke: 'merokok', hello: 'halo', world: 'dunia', thank: 'terima kasih',
};

export const WORD_ID_EN = Object.entries(WORD_EN_ID).reduce(
  (acc, [en, id]) => {
    if (id && !acc[id]) acc[id] = en;
    return acc;
  },
  { saya: 'i', kamu: 'you', kami: 'we', dia: 'he', tidak: 'not', pernah: 'ever', selamat: 'good', pagi: 'morning' }
);

export const PHRASE_ID_EN = Object.entries(PHRASE_EN_ID).reduce((acc, [en, id]) => {
  acc[id.toLowerCase().replace(/[.,!?]/g, '').trim()] = en;
  return acc;
}, {});
