export interface Animation {
  slug: string;
  title: string;
  topic: string;
  summary: string;
  /** The paper the clip cites, as the clip prints it. */
  source?: string;
  /** File names under public/media, without the base path. */
  video: string;
  poster: string;
  seconds: number;
}

export const catalog: Animation[] = [
  {
    slug: "drude",
    title: "Drude: la conductividad",
    topic: "Electromagnetismo",
    summary:
      "Electrones libres chocan con una red de iones. El campo E los empuja y la resistividad sale de ρ = m / (n e² τ).",
    video: "drude.mp4",
    poster: "drude.png",
    seconds: 24,
  },
  {
    slug: "classical-failure",
    title: "La falla clásica",
    topic: "Física del estado sólido",
    summary:
      "Drude predice C = 3R/2 = 12,5 J/(mol K) para los electrones del cobre. A 300 K se mide 0,21: unas 60 veces menos.",
    video: "classical-failure.mp4",
    poster: "classical-failure.png",
    seconds: 16,
  },
  {
    slug: "sommerfeld",
    title: "Sommerfeld: ondas en una caja",
    topic: "Física del estado sólido",
    summary:
      "Los electrones llenan los estados k de menor energía, dos por punto (Pauli), hasta la esfera de Fermi. En el cobre E_F = 7,0 eV.",
    video: "sommerfeld.mp4",
    poster: "sommerfeld.png",
    seconds: 12,
  },
  {
    slug: "hall",
    title: "Efecto Hall",
    topic: "Física del estado sólido",
    summary:
      "Un campo B desvía los portadores hacia un borde y aparece un voltaje V_H. Su signo dice la carga de los portadores: R_H = −1/(ne) = −7,4 × 10⁻¹¹ m³/C en el cobre.",
    video: "hall.mp4",
    poster: "hall.png",
    seconds: 16,
  },
  {
    slug: "lorenz",
    title: "Atractor de Lorenz",
    topic: "Sistemas dinámicos",
    summary:
      "Una sola órbita de σ = 10, ρ = 28, β = 8/3, pintada por su rapidez. El exponente λ₁ ≈ 0,90 mide el caos y la dimensión de Kaplan-Yorke da D ≈ 2,06.",
    source: "E. N. Lorenz, Journal of the Atmospheric Sciences 20, 130 (1963)",
    video: "lorenz.mp4",
    poster: "lorenz.png",
    seconds: 8,
  },
  {
    slug: "thomas",
    title: "Atractor de Thomas",
    topic: "Sistemas dinámicos",
    summary:
      "Una sola órbita del sistema de Thomas con b = 0,1998, pintada por su rapidez. El exponente λ₁ ≈ 0,036 es pequeño y la suma de los tres exponentes es −3b: el volumen se contrae.",
    source: "R. Thomas, Int. J. Bifurcation Chaos 9, 1889 (1999)",
    video: "thomas.mp4",
    poster: "thomas.png",
    seconds: 8,
  },
  {
    slug: "rossler",
    title: "Atractor de Rössler",
    topic: "Sistemas dinámicos",
    summary:
      "Una sola órbita del sistema de Rössler con a = b = 0,2 y c = 5,7, pintada por su rapidez. El exponente λ₁ ≈ 0,073 es positivo, D_KY ≈ 2,01 y el volumen se contrae.",
    source: "O. E. Rössler, Phys. Lett. A 57, 397 (1976)",
    video: "rossler.mp4",
    poster: "rossler.png",
    seconds: 8,
  },
  {
    slug: "pulsar",
    title: "Ondas gravitacionales",
    topic: "Relatividad",
    summary:
      "El campo r·h₊ que emite el púlsar binario PSR B1913+16 (Hulse y Taylor) en el plano de la órbita, con e = 0,617 y P = 7,75 h. La onda llega con retardo r/c y el patrón se repite cada período.",
    video: "pulsar.mp4",
    poster: "pulsar.png",
    seconds: 6,
  },
  {
    slug: "argon",
    title: "Argón líquido",
    topic: "Física estadística",
    summary:
      "864 átomos de argón a 94,4 K, simulados con Lennard-Jones y sin termóstato. Un átomo rojo deja su camino. El histograma compara cuánto se mueven con el azar, y el parámetro no gaussiano α₂ llega a su máximo cerca de 2 ps y vuelve a 0.",
    video: "argon.mp4",
    poster: "argon.png",
    seconds: 27,
  },
  {
    slug: "chua",
    title: "Atractor de Chua",
    topic: "Sistemas dinámicos",
    summary:
      "El circuito de Chua con una resistencia lineal por tramos: una sola órbita dibuja dos espirales. El color marca la rapidez. El exponente de Lyapunov λ₁ ≈ 0,42 da la dimensión de Kaplan-Yorke 2,10, y la suma de los exponentes coincide con la divergencia media del campo.",
    source: "T. Matsumoto, IEEE Trans. Circuits Syst. 31, 1055 (1984)",
    video: "chua.mp4",
    poster: "chua.png",
    seconds: 8,
  },
  {
    slug: "sprott",
    title: "El flujo caótico más simple",
    topic: "Sistemas dinámicos",
    summary:
      "La ecuación de tercer orden de Sprott, con un solo término no lineal y A = 2,017. El color marca la rapidez. El exponente λ₁ ≈ 0,057 da la dimensión de Kaplan-Yorke 2,03, y la suma de los exponentes es −A: el volumen se contrae a ritmo constante.",
    source: "J. C. Sprott, Phys. Lett. A 228, 271 (1997)",
    video: "sprott.mp4",
    poster: "sprott.png",
    seconds: 8,
  },
];

export function mediaUrl(file: string, base: string = import.meta.env.BASE_URL): string {
  return `${base}media/${file}`;
}

export function findAnimation(slug: string): Animation | undefined {
  return catalog.find((item) => item.slug === slug);
}
