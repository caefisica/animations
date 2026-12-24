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
    slug: "modes",
    title: "Un solo lazo lleva el modo 1",
    topic: "Biofísica",
    summary:
      "El análisis de componentes principales separa los movimientos de la cPLA₂ en modos. El primero reúne el 26,4 % de la varianza, y casi todo está en un lazo de 46 residuos. Su distribución no es gaussiana: las 15 simulaciones se reparten entre varias posiciones del lazo.",
    source: "Braza, Dennis y Amaro, J. Phys. Chem. Lett. 2025",
    video: "modes.mp4",
    poster: "modes.png",
    seconds: 18,
  },
  {
    slug: "c2",
    title: "Estabilización del dominio C2 por Ca²⁺",
    topic: "Biofísica",
    summary:
      "El dominio C2 ancla la cPLA₂ a la membrana. Con calcio y PIP₂ fluctúa un 37 % menos que en agua, porque se mece menos contra el resto de la proteína. La diferencia es de 2,1 σ con tres réplicas.",
    source: "Braza, Dennis y Amaro, J. Phys. Chem. Lett. 2025",
    video: "c2.mp4",
    poster: "c2.png",
    seconds: 18,
  },
  {
    slug: "lipase",
    title: "cPLA₂ en una membrana del retículo endoplasmático",
    topic: "Biofísica",
    summary:
      "La fosfolipasa A₂ citosólica se apoya en la membrana con su dominio C2, que sujeta dos iones de calcio. Una simulación publicada la sigue durante 500 ns: el cuerpo de la proteína gira mientras el dominio C2 sigue junto a la membrana.",
    source: "Braza, Dennis y Amaro, J. Phys. Chem. Lett. 2025",
    video: "lipase.mp4",
    poster: "lipase.png",
    seconds: 17,
  },
  {
    slug: "spike",
    title: "El campo eléctrico de la espiga del SARS-CoV-2",
    topic: "Biofísica",
    summary:
      "El potencial eléctrico en la superficie de la espiga: rojo donde es negativo y azul donde es positivo. La carga neta pasa de −39 e en el virus original a −24 e en la variante Delta.",
    source: "Kim et al., ACS Cent. Sci. 2022",
    video: "spike.mp4",
    poster: "spike.png",
    seconds: 30,
  },
  {
    slug: "protease",
    title: "La proteasa principal del SARS-CoV-2 y su inhibidor",
    topic: "Biofísica",
    summary:
      "La proteasa principal corta las proteínas del virus. El inhibidor N3 ocupa el sitio donde ocurre el corte. Una simulación publicada sigue a los dos durante 200 ns, con el inhibidor sin enlace químico a la proteína.",
    source: "Sztain, Amaro y McCammon, J. Chem. Inf. Model. 2021",
    video: "protease.mp4",
    poster: "protease.png",
    seconds: 17,
  },
  {
    slug: "exon",
    title: "Cómo corrige su ARN el SARS-CoV-2",
    topic: "Biofísica",
    summary:
      "La proteína nsp14 retira los nucleótidos erróneos del ARN del virus. Dos iones de magnesio sostienen el enlace que se corta. En tres simulaciones publicadas, la distancia entre un ion y ese enlace casi no cambia: 3,32 Å.",
    source: "Moeller et al., PNAS 2022 · Riccio et al., J. Biol. Chem. 2022",
    video: "exon.mp4",
    poster: "exon.png",
    seconds: 25,
  },
  {
    slug: "hinge",
    title: "La bisagra de nsp14",
    topic: "Biofísica",
    summary:
      "La proteína nsp14 del SARS-CoV-2 tiene dos partes unidas por una bisagra. Con una parte fija, la otra oscila entera y el ángulo entre ellas va de 115° a 150°. El sitio que corta el ARN apenas se mueve.",
    source: "Moeller et al., PNAS 2022",
    video: "hinge.mp4",
    poster: "hinge.png",
    seconds: 28,
  },
  {
    slug: "helix",
    title: "Híbrido de ARN y ADN",
    topic: "Biofísica",
    summary:
      "Una hebra de ARN unida a una de ADN gira junto a un dúplex de ADN. Las esferas verdes son el oxígeno que el azúcar del ARN tiene de más. Con él la hélice se acorta y sus pares de bases se inclinan. Son dos estructuras medidas con rayos X, de diez pares cada una.",
    source: "Horton y Finzel, 1996 (1FIX) · Grzeskowiak et al., 1991 (1D23)",
    video: "helix.mp4",
    poster: "helix.png",
    seconds: 10,
  },
  {
    slug: "learner",
    title: "Qué aprende una red neuronal",
    topic: "Física estadística",
    summary:
      "Una red aprende la energía del dipéptido de alanina con doscientas mil formas de una simulación. Donde la molécula estuvo, falla por 0,15 kJ/mol. Donde nunca estuvo, falla por 13,6 y no avisa. Cinco redes entrenadas por separado sí avisan: discuten justo ahí, y con 200 ejemplos en ese lugar el fallo baja a la mitad.",
    video: "learner.mp4",
    poster: "learner.png",
    seconds: 234,
  },
  {
    slug: "alanine",
    title: "Superficie de energía potencial",
    topic: "Física estadística",
    summary:
      "El dipéptido de alanina gira sobre dos enlaces y su energía dibuja un relieve con tres valles. Pasar entre los dos más hondos cuesta 8,2 kJ/mol y ocurre a cada rato a 300 K. Llegar al tercero cuesta 36 kJ/mol, una travesía cada 345 ns, y por eso queda vacío en una corrida de 20 ns.",
    video: "alanine.mp4",
    poster: "alanine.png",
    seconds: 30,
  },
  {
    slug: "ice",
    title: "¿Qué tan rápido crece el hielo?",
    topic: "Física estadística",
    summary:
      "Cada molécula de agua se une a cuatro vecinas y forma anillos de seis. Una simulación cuenta cuántas ya son hielo y mide la velocidad del frente a cuatro temperaturas. Más frío empuja más, pero también frena a las moléculas: entre 250 y 260 K el hielo crece a 0,7 Å/ns, y a 230 K, a 0,1.",
    video: "ice.mp4",
    poster: "ice.png",
    seconds: 30,
  },
  {
    slug: "ice-film",
    title: "Hielo creciendo",
    topic: "Física estadística",
    summary:
      "4800 moléculas de agua a 250 K, unos 20 grados por debajo del punto de fusión de este modelo. El hielo avanza desde los dos lados y las moléculas del líquido se acomodan en anillos de seis.",
    video: "ice-film.mp4",
    poster: "ice-film.png",
    seconds: 32,
  },
  {
    slug: "salt",
    title: "Cómo se disuelve la sal",
    topic: "Física estadística",
    summary:
      "Un cristal de 216 iones se deshace en agua a 300 K. Un ion de una esquina tiene tres vecinos de carga opuesta y uno del interior tiene seis, así que las esquinas salen primero. En 20 ns se van todas las esquinas y aristas, un tercio de las caras y ningún ion del interior.",
    video: "salt.mp4",
    poster: "salt.png",
    seconds: 30,
  },
  {
    slug: "salt-film",
    title: "La sal se disuelve",
    topic: "Física estadística",
    summary:
      "El cristal de 216 iones visto de cerca durante 6 ns en agua a 300 K. Los iones se sueltan de uno en uno desde la superficie y se alejan entre las moléculas de agua, mientras el cubo pierde sus esquinas y se redondea.",
    video: "salt-film.mp4",
    poster: "salt-film.png",
    seconds: 10,
  },
  {
    slug: "dppc",
    title: "La membrana se derrite",
    topic: "Física estadística",
    summary:
      "Una bicapa de 242 lípidos se enfría de 330 a 270 K y se calienta de vuelta. En frío las colas se estiran y cada lípido ocupa 0,460 nm² en lugar de 0,633. Se ordena a 289 K y se derrite a 321 K, porque en 250 ns no alcanza a seguir el cambio de temperatura.",
    video: "dppc.mp4",
    poster: "dppc.png",
    seconds: 30,
  },
  {
    slug: "membrane",
    title: "Membrana neuronal",
    topic: "Biofísica",
    summary:
      "El canal de potasio TRAAK en una membrana de 472 lípidos POPC, con agua y sal, a 310 K. La membrana aparece cortada para ver las colas de los lípidos, y la caja simulada se repite hacia los lados y hacia el fondo.",
    video: "membrane.mp4",
    poster: "membrane.png",
    seconds: 15,
  },
  {
    slug: "trpcage",
    title: "Desplegamiento térmico de una proteína",
    topic: "Biofísica",
    summary:
      "La proteína Trp-cage a 300 K junto a la misma a la que se le sube la temperatura a 500 K. La que se calienta aguanta 2,3 ns y luego se despliega: su parte en hélice baja de 50 a 1 % y sus puentes de hidrógeno de 7,4 a 1,9.",
    video: "trpcage.mp4",
    poster: "trpcage.png",
    seconds: 30,
  },
  {
    slug: "surface",
    title: "El agua tira hacia dentro",
    topic: "Física estadística",
    summary:
      "Una placa de 2165 moléculas de agua con vacío arriba y abajo. La diferencia entre las presiones da la tensión superficial: 68,1 mN/m con TIP4P/2005 a 300 K, contra 71,7 del agua real. Entre cinco modelos de agua va de 50,6 a 76,0, y al calentar hasta 550 K cae a 19,5.",
    video: "surface.mp4",
    poster: "surface.png",
    seconds: 36,
  },
  {
    slug: "drop",
    title: "Una gota sobre grafito",
    topic: "Física estadística",
    summary:
      "Una gota de 2201 moléculas de agua sobre tres láminas de grafito. El círculo ajustado a su perfil toca la pared a 84°. Si la pared atrae menos, el ángulo sube a 124°; si atrae más, la gota se extiende hasta volverse una película.",
    video: "drop.mp4",
    poster: "drop.png",
    seconds: 30,
  },
  {
    slug: "tube",
    title: "Agua dentro de un nanotubo",
    topic: "Física estadística",
    summary:
      "Una hoja de grafeno se enrolla en un tubo tan angosto que el agua entra en fila, una molécula detrás de otra. Todas apuntan hacia el mismo lado, hasta que la fila entera se da la vuelta. Si el carbono atrae menos al agua, el tubo pasa más tiempo vacío.",
    video: "tube.mp4",
    poster: "tube.png",
    seconds: 36,
  },
  {
    slug: "graphene",
    title: "La brecha que el grafeno no tiene",
    topic: "Física del estado sólido",
    summary:
      "El grafeno no tiene brecha, pero un cálculo publicado muestra 22,6 meV. La causa es un redondeo: el camino pasa por 0,333 y no por 1/3, así que no toca el punto donde se unen las bandas. Con esa corrección, la brecha del grafeno sobre BC₃ baja de 59,9 a 58,9 meV y sobre B₄C₃, de 21,5 a 17,9 meV. Datos de Nanomaterials 14, 1659 (2024).",
    video: "graphene.mp4",
    poster: "graphene.png",
    seconds: 30,
  },
  {
    slug: "hysteresis",
    title: "Un imán que se resiste a girar",
    topic: "Física del estado sólido",
    summary:
      "Un campo magnético empuja a una partícula de maghemita de 4 nm para que se dé la vuelta. Ella aguanta y luego gira de golpe. Si el campo cambia deprisa, hace falta uno mayor: 1,68 T con 3 ps por escalón y 0,86 T con 100 ps.",
    video: "hysteresis.mp4",
    poster: "hysteresis.png",
    seconds: 24,
  },
  {
    slug: "maghemite",
    title: "Una nanopartícula magnética que se calienta",
    topic: "Física estadística",
    summary:
      "Cada hierro de una partícula de maghemita de 4 nm es una flecha que tira de sus vecinas. En frío, dos grupos de flechas apuntan en sentidos opuestos y, como uno es mayor, queda un imán. Al calentar, un muestreo Monte Carlo muestra cómo ese orden se pierde cerca de los 850 K.",
    video: "maghemite.mp4",
    poster: "maghemite.png",
    seconds: 24,
  },
  {
    slug: "tracer",
    title: "Una bolita a la deriva en argón líquido",
    topic: "Física estadística",
    summary:
      "Unos 3800 átomos de argón a 94,4 K empujan sin parar a una bolita casi dos veces más ancha que ellos. Ningún golpe la lleva lejos, pero la suma de todos la hace vagar al azar. La línea naranja es el camino que recorre en 96 ps, y la cámara la sigue.",
    video: "tracer.mp4",
    poster: "tracer.png",
    seconds: 27,
  },
  {
    slug: "pinn",
    title: "Redes informadas por la física",
    topic: "Aprendizaje automático",
    summary:
      "Una red neuronal aprende el movimiento de un péndulo con solo doce mediciones. Entrenada solo con datos, falla en cuanto se acaban los puntos. Si además debe cumplir la ecuación de movimiento, acierta también donde nadie midió.",
    source:
      "Raissi, Perdikaris y Karniadakis, J. Comput. Phys. 378, 686 (2019)",
    video: "pinn.mp4",
    poster: "pinn.png",
    seconds: 30,
  },
  {
    slug: "cascade",
    title: "La cascada de energía",
    topic: "Mecánica de fluidos",
    summary:
      "Un remolino grande se rompe en tubos cada vez más finos y su energía acaba en calor. Un modelo de capas sigue esa energía de escala en escala y muestra la anomalía disipativa: la disipación casi no cambia aunque la viscosidad baje cinco décadas.",
    video: "cascade.mp4",
    poster: "cascade.png",
    seconds: 30,
  },
  {
    slug: "packet",
    title: "El paquete de ondas libre",
    topic: "Mecánica cuántica",
    summary:
      "Una onda plana llena todo el espacio; veinte ondas sumadas ya forman un paquete. El paquete viaja a la velocidad de grupo, el doble que sus crestas, y se ensancha con el tiempo. El paquete de Airy no se ensancha: acelera sin que ninguna fuerza actúe sobre él.",
    source: "M. V. Berry y N. L. Balazs, Am. J. Phys. 47, 264 (1979)",
    video: "packet.mp4",
    poster: "packet.png",
    seconds: 42,
  },
  {
    slug: "cluster",
    title: "Cien átomos de argón, de sólido a gas",
    topic: "Física estadística",
    summary:
      "Cien átomos que se atraen con el potencial de Lennard-Jones forman un cristal a 1 K. Al calentarlos hasta 200 K en un nanosegundo, el cristal se funde en una gota y la gota se evapora átomo por átomo.",
    video: "cluster.mp4",
    poster: "cluster.png",
    seconds: 25,
  },
  {
    slug: "phonons",
    title: "Los fonones de un cristal de argón",
    topic: "Física del estado sólido",
    summary:
      "Una dinámica molecular de 2304 átomos de argón en una red triangular basta para medir sus fonones. A 1 K, un fonón típico vive 61 ps; a 40 K, los choques con otros fonones lo reducen a 0,8 ps, y sus líneas nítidas se ensanchan hasta mezclarse.",
    video: "phonons.mp4",
    poster: "phonons.png",
    seconds: 30,
  },
  {
    slug: "dft",
    title: "La teoría del funcional de la densidad",
    topic: "Física del estado sólido",
    summary:
      "La densidad basta para fijar la energía de un átomo: para el neón, una función de 3 variables en vez de 30. El ciclo de Kohn-Sham la encuentra en 37 vueltas y da −128,227 Ha. La aproximación local tiene un precio: el electrón del hidrógeno siente su propio campo, y sale −0,446 Ha en vez de −0,5.",
    source: "W. Kohn y L. J. Sham, Phys. Rev. 140, A1133 (1965)",
    video: "dft.mp4",
    poster: "dft.png",
    seconds: 45,
  },
  {
    slug: "silicon",
    title: "Las bandas del silicio",
    topic: "Física del estado sólido",
    summary:
      "Los electrones internos ocupan el pozo profundo del núcleo, y los de valencia sienten un potencial débil. Con solo tres valores de ese potencial salen las bandas del silicio: un gap indirecto de 0,82 eV, frente a 1,12 eV medidos. La misma cuenta muestra la carga acumulada a mitad de cada enlace.",
    source: "M. L. Cohen y T. K. Bergstresser, Phys. Rev. 141, 789 (1966)",
    video: "silicon.mp4",
    poster: "silicon.png",
    seconds: 30,
  },
  {
    slug: "dos",
    title: "La densidad de estados",
    topic: "Física del estado sólido",
    summary:
      "Contar los estados de cada energía basta para llegar de las bandas a lo que se mide. En el aluminio la cuenta sigue la raíz de E de los electrones libres. En el silicio se abre un gap, y a 300 K solo hay unos 2 × 10⁻¹⁰ electrones por celda en la conducción.",
    source: "M. L. Cohen y T. K. Bergstresser, Phys. Rev. 141, 789 (1966)",
    video: "dos.mp4",
    poster: "dos.png",
    seconds: 45,
  },
  {
    slug: "heteronuclear",
    title: "Enlace covalente, polar e iónico",
    topic: "Física del estado sólido",
    summary:
      "Si los dos átomos son distintos, el electrón del enlace se carga hacia el de menor energía. Un solo número, x = Δ/|β|, lleva del enlace covalente puro al iónico, y el HeH⁺ queda en medio. El orden de enlace dice qué moléculas existen: con cuatro electrones, el He₂ no se forma.",
    video: "heteronuclear.mp4",
    poster: "heteronuclear.png",
    seconds: 45,
  },
  {
    slug: "molecule",
    title: "La molécula diatómica",
    topic: "Física del estado sólido",
    summary:
      "Dos átomos iguales comparten un electrón y su nivel se parte en dos. En el de enlace la carga se junta entre los núcleos; en el de antienlace queda un plano sin carga. La curva de energía del H₂⁺ tiene su mínimo en 1,32 Å, y con dos electrones el H₂ se acorta a 0,73 Å.",
    video: "molecule.mp4",
    poster: "molecule.png",
    seconds: 45,
  },
  {
    slug: "bonding",
    title: "Tipos de enlace y energía de cohesión",
    topic: "Física del estado sólido",
    summary:
      "Un sólido se mantiene unido por la atracción entre sus átomos, hasta que Pauli los frena. En el NaCl la suma de cargas solo converge por cubos neutros. El argón se une con la fuerza débil de London y el diamante comparte electrones: de 0,02 a 8,9 eV por átomo.",
    video: "bonding.mp4",
    poster: "bonding.png",
    seconds: 45,
  },
  {
    slug: "bravais",
    title: "Redes de Bravais y red recíproca",
    topic: "Física del estado sólido",
    summary:
      "Solo hay 14 redes en tres dimensiones, repartidas en 7 sistemas. Cada una tiene su red recíproca, y la difracción la muestra. Al sumar una base salen el NaCl, el silicio y el magnesio; en el silicio la base apaga la reflexión 200.",
    video: "bravais.mp4",
    poster: "bravais.png",
    seconds: 45,
  },
  {
    slug: "periodic",
    title: "El electrón en un potencial periódico",
    topic: "Física del estado sólido",
    summary:
      "La red mezcla solo las ondas planas que difieren en un vector G. En el borde de la zona eso abre un gap de 2,76 eV, cerca de 2|V₁| = 2,72 eV, y deja dos ondas estacionarias: una junta la carga sobre los iones y la otra entre ellos.",
    video: "periodic.mp4",
    poster: "periodic.png",
    seconds: 45,
  },
  {
    slug: "bands",
    title: "La teoría de bandas",
    topic: "Física del estado sólido",
    summary:
      "Las energías permitidas de un cristal forman bandas. En el aluminio, E_F = 11,62 eV corta las bandas y el metal conduce. En el silicio cae en un gap indirecto: el cálculo da 0,82 eV y la medida 1,12 eV.",
    source: "M. L. Cohen y T. K. Bergstresser, Phys. Rev. 141, 789 (1966)",
    video: "bands.mp4",
    poster: "bands.png",
    seconds: 45,
  },
  {
    slug: "dla",
    title: "Agregación limitada por difusión",
    topic: "Física estadística",
    summary:
      "12 000 partículas llegan una a una con un paseo al azar y se pegan al tocar el agregado, como el cobre que se deposita en una electrólisis. El número de partículas crece como N(r) ∝ r^d_f con d_f = 1,68: más que una línea y menos que una superficie.",
    source: "T. A. Witten y L. M. Sander, Phys. Rev. Lett. 47, 1400 (1981)",
    video: "dla.mp4",
    poster: "dla.png",
    seconds: 34,
  },
  {
    slug: "electron-gas",
    title: "El gas de electrones",
    topic: "Física del estado sólido",
    summary:
      "Drude trata los electrones del cobre como un gas clásico: explica la conductividad, σ = n e² τ / m, pero predice un calor específico unas 60 veces mayor que el medido. Sommerfeld los trata como ondas que llenan una esfera, dos por estado, hasta E_F = 7,0 eV.",
    video: "electron-gas.mp4",
    poster: "electron-gas.png",
    seconds: 45,
  },
  {
    slug: "fermi",
    title: "La esfera de Fermi",
    topic: "Física del estado sólido",
    summary:
      "Los electrones llenan los estados de menor energía hasta el radio k_F = (3π²n)^(1/3). Al calentar el metal solo cambian los que están a unos k_BT de la superficie. Por eso el calor específico crece en proporción a T y queda muy por debajo del valor clásico.",
    video: "fermi.mp4",
    poster: "fermi.png",
    seconds: 45,
  },
  {
    slug: "hall",
    title: "Efecto Hall",
    topic: "Física del estado sólido",
    summary:
      "Un campo magnético empuja los electrones hacia un borde de la placa hasta que el campo de Hall los frena. Medir R_H = −1/(ne) cuenta los portadores: los alcalinos cumplen, pero en Be, Mg y Al el signo sale al revés, como si la corriente la llevaran huecos.",
    video: "hall.mp4",
    poster: "hall.png",
    seconds: 45,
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
      "864 átomos de argón a 94,4 K, simulados con Lennard-Jones y sin termóstato. Un átomo rojo deja su camino. El histograma compara cuánto se mueven con el azar, y el parámetro no gaussiano α₂ llega a su máximo a los 2,2 ps y vuelve a 0.",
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
