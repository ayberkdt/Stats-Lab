"""Evaluation cache keys, seed folding, comparison caveat and strict record loading.

The seed references are values printed by the earlier derivation for roots and
keys below ``2**64`` (which must not change) and structural properties of the
folding for wider integers; the cache and record tests are exact by construction.
"""

from __future__ import annotations

import json
import math
import random
import unittest
import warnings

from uncertis.core.evidence_records import (
    DesignCandidate,
    ObservationBatch,
    ResultEvidence,
)
from uncertis.core.random_streams import RandomStream, derive_seed, resolve_stream
from uncertis.measurement.data.dataset_splits import plan_unit_split
from uncertis.methodlab.simulation_study import (
    DataGeneratingMechanism,
    Method,
    MethodOutput,
    StudyProtocol,
    run_simulation_study,
)
from uncertis.stats.distributions import Normal
from uncertis.uq import EvaluationCache
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.verification.vocabulary import QuantityOfInterest
from uncertis.workflow import CampaignBudget, ExperimentCampaign
from uncertis.workflow.campaign import CampaignIntegrityError

DERIVE_TABLE = [
    (0, (), 16294208416658607535),
    (1, ("", 3734953753379918650), 18387556811259851797),
    (2, (14045527365052524726, "", 78), 9719413221283632498),
    (5, ("",), 12307664992437525235),
    (4294967296, (), 14135772400868000056),
    (9223372036854775808, ("chain", 2), 8973501785875020238),
    (18446744073709551615, (13051689512093302964, "x y", 26), 5527118074904869056),
    (2, ("x y",), 9552676826490382047),
    (4110778350, (), 686989385857960914),
    (26, ("block", 944694), 17501193287381786966),
    (98, (14963155665259604448, "\xe9", 148), 2028646959949433844),
    (397459490050335080, ("a",), 17488363298404915916),
    (58671, (), 11471914427391611442),
    (334008985683650111, ("a", 5383028157552378289), 10687479589262052689),
    (1195701216, (15367023048561478618, "block", 121), 10677067716940854296),
    (7498222758570968607, ("chain",), 8915114066912299141),
    (1587017208, (), 6244342665485621771),
    (952241851, ("x y", 11403661055074930996), 17665365676293669946),
    (1518272269, (17187309665179873477, "chain", 371), 1263413198646544701),
    (3057446242330670812, ("split",), 9565111191618892443),
    (11914218341201885550, (), 17482995730919797275),
    (1125526979792790694, ("\xe9", 2), 8053802130271865282),
    (45458, (6867569846565313334, "\xe9", 831), 9384054128127948563),
    (42185, ("a",), 9972872663348933192),
    (14427662581939047866, (), 5701965396734361130),
    (3691527220, ("chain", 447537651436751253), 13401987215354798536),
    (6191659301014221295, (7202460368467507927, "split", 438), 4516366996264659058),
    (1862407299, ("block",), 12436802089737506631),
    (510292175728240706, (), 17061754077526665627),
    (15503796798043, ("\xe9", 15267053641277237420), 8061531075836428158),
    (9018578551299555824, (1004648497650205035, "x y", 630), 474806571449996156),
    (14051639871803016285, ("block",), 17886429474951482477),
    (190115902948399, (), 17268590265117296495),
    (231576122040680, ("x y", 10540504278513151994), 17195081863530760740),
    (9082712115634034145, (8962658346748929637, "\xe9", 252), 4078844173749148762),
    (92989150511449, ("",), 7471015602798751247),
    (224921437783726, (), 7376592783626850467),
    (61603, ("a", 5), 1171500047891651045),
    (175, (6801161124061982445, "block", 162), 15779093754815230789),
    (556941106, ("block",), 1255076220837075390),
    (51, (), 6762955539682377832),
    (6120231532975267132, ("chain", 500046), 6282847951051553592),
    (54, (13057896538513695765, "x y", 45), 16484575979337223281),
    (7203907621134892045, ("\xe9",), 4279495803033890849),
    (16763173111255969710, (), 6517999687006298289),
    (15231582608116389749, ("block", 105188), 2033747753354692462),
    (151, (9107009870092394915, "", 935), 3813316959215168043),
    (20609577138303, ("block",), 15969877638537175671),
    (95241318943542, (), 16662545021148224091),
    (2181103887, ("a", 927430), 385418158085077950),
    (253, (12531821792959942471, "split", 412), 7369179460695416517),
    (44199656280102, ("a",), 10045872202573840016),
    (10956513487544470669, (), 12884948138855245915),
    (8929113061758251491, ("chain", 0), 11615586984763868398),
    (93496009051101, (12108831903945224458, "x y", 330), 9920009369803368338),
    (30893, ("split",), 12306463382075471529),
    (145, (), 6443721252915813847),
    (86846395502029, ("", 6145911384728925664), 9308029826363780252),
    (226, (12774568228000426783, "x y", 954), 15560369963457770755),
    (3975006168, ("a",), 3353529004743917834),
    (50, (), 13477024926058894539),
    (2456861919, ("", 1010933), 16806169927355790807),
    (55731, (12085774808446093284, "x y", 741), 3907088403909356038),
    (3658803507, ("x y",), 16374678185189175985),
    (119076663776198, (), 4492476273586176326),
    (13108, ("x y", 5), 13826780807846703959),
    (6971625969504921673, (11438452237600401066, "", 996), 4509252061128490487),
    (7674019201439653812, ("block",), 9456909917129476120),
    (6601681459069109667, (), 16691864268007142155),
    (209, ("block", 15720869801240914691), 16533494702344763768),
    (64651116815344, (12293914708582378010, "\xe9", 453), 17397825691142710289),
    (934318048, ("a",), 12850560275227294125),
    (7414457632289591502, (), 14356224258448567942),
    (48476, ("\xe9", 381924), 13225988486066378288),
    (97150692, (16371456813011810601, "\xe9", 294), 4914658589979036740),
    (1808485984, ("x y",), 2743199056562764839),
    (110873566595090, (), 14221041311750778532),
    (73667175352979, ("x y", 0), 7852362260261642379),
    (273623920076211, (2091911579640604112, "", 561), 7252868532809963196),
    (107098952948470, ("block",), 4570555564047653844),
    (10565932001999837023, (), 7933280719324997864),
    (247, ("block", 0), 137861514752506131),
    (2913711006, (13095182001067018945, "chain", 918), 4173610718218138840),
    (42, ("chain",), 16067329862541874417),
    (254, (), 15721607689647135745),
    (3255454996877205623, ("a", 911939), 15201402159804089804),
    (3500130734992078196, (1816520428353306433, "", 722), 15559743595323415293),
    (162086607259305, ("x y",), 11042037822611809083),
    (53853, (), 8380065956195483611),
    (67, ("x y", 5), 14042217194190489779),
    (948787911, (7737173316219697470, "a", 129), 7887328568835872193),
    (110, ("a",), 9781796026939993065),
    (62, (), 3616225228971510762),
    (3293467918284766161, ("", 963524), 17014515054295867480),
    (3089721751, (5891282564771406650, "\xe9", 408), 9241802668569015782),
    (107280735172330420, ("block",), 8114083003386129641),
    (648203483143342929, (), 16145057156025863073),
    (47808, ("\xe9", 25829369576092606), 8533868802455724407),
    (171, (12506364018232611988, "block", 926), 6796040144521935408),
    (206, ("",), 14765666905950581920),
    (9, (), 12587370737594032228),
    (7085951349189296376, ("block", 6), 14427087583718761223),
    (44, (8151608703054666749, "split", 68), 15751733011166145314),
    (3117062422910876321, ("x y",), 1918927573140791115),
    (1215521807, (), 16227194183293148473),
    (1767239540978989350, ("", 865126), 16686304943760723675),
    (25, (12563956073304081157, "a", 719), 14672982598519148008),
    (57463660978353, ("\xe9",), 10911581207059898302),
    (4511304819079710776, (), 7348477548107452521),
    (30, ("chain", 4), 1786764253560371641),
    (8982873572214233498, (2065225452199481277, "split", 12), 3732649267122164146),
    (194156328423484, ("split",), 1968421924198317285),
    (3855343384, (), 7135664406111370865),
    (1866236587699858583, ("split", 3), 12704301892853252920),
    (255, (8498789570123061520, "\xe9", 611), 2979455907347961121),
    (7038649511695034337, ("split",), 9852211510659251846),
    (137362100982639, (), 15440930769307829587),
    (8237092610043306275, ("split", 556646284298770971), 3685428236130526668),
    (17911598681466869096, (14671013793743217577, "block", 482), 14278114770574531960),
    (54974425, ("x y",), 8851158819625579866),
    (10648999835735484668, (0, 3231517656914214906, "", "split"), 2481506603267417810),
    (6217439744214844922, ("chain", 7734453843193495559, "a"), 5166388835807503437),
    (8677623603868443180, (), 3956173876414033607),
    (18228839866583091269, (842731717197,), 12231938678862007773),
    (12083737558390026076, (377099573732,), 7182037663659311722),
    (537260495038794922, ("block",), 3762764257707547875),
    (
        8016522516460221845,
        (639778251072, 8527696201643092543, 30337238095, 9750874933240751445),
        7379409219400987752,
    ),
    (11053359916648196383, ("block",), 9287209912370746036),
    (13477635913568052882, ("a",), 1365353761804657317),
    (16872848910720879609, ("chain", "chain"), 16464557959640012698),
    (11436188645688600179, (1,), 3086187500719819986),
    (38070305870012432, ("split", "a", 169867747949), 12001433160121880451),
    (
        11406372061814435510,
        (10320558908763207583, 296607717847, 8920430069991025752),
        3104088878191060118,
    ),
    (9927208759216601281, ("", "\xe9"), 3282697922669249564),
    (11051167434618204945, ("a",), 17513556978013796718),
    (6806677385445609274, ("", 10539657405165436726, "x y", "a"), 10525426183179085853),
    (9578594794086901273, (0, "split", 597215467748), 17221174447202799572),
    (6865271244967315700, (), 7056289070337173203),
    (7160742916596434358, (1, "x y"), 10333865454376748678),
    (13587365266522775650, (532371300105, 0, ""), 3455466392680920268),
    (11787650544695463178, (), 9413683148663127624),
    (12935893444385429334, (), 13851258990897842341),
    (17450208054454070314, (0, "\xe9", 595514726747, "a"), 11398771562940373194),
    (2033119313612771605, ("\xe9", 15983872754411025440), 7257617044504656783),
    (9701306640642614116, (7128545541824200183, "split", "", "a"), 3109854879373576680),
    (
        719797516379745088,
        (214674150670, 86022128786, "a", 15771952101764855632),
        10669569360840129853,
    ),
    (11407598547063601885, (0, 10973311027226006192), 862181293711388996),
    (10104749432168463851, (), 8758832935099214007),
    (4421245662728976773, ("a",), 15904217685783221786),
    (4824958317245441820, (36429701678, 744673012977), 6879891371849412119),
    (15136960659271310324, ("split", "", "split", ""), 2886111271823902015),
    (3643053435140397408, ("chain",), 14771697507622119144),
    (
        9322205094013880397,
        ("chain", 14376725894633099493, "x y", 8381837257730208260),
        17733537193432861978,
    ),
    (8689019140781914973, (0, 14809249125908994513, ""), 4795303381782942752),
    (10067993034419328771, (), 11873850723154080238),
    (9508884055450532651, (1,), 399785082389161456),
    (965761384086105018, (1, 6023743611755541458), 316895790775465417),
    (11171429471395325737, ("", "chain", "a", 566153970735), 11810897032700456650),
    (17526992025553010706, (0, "split"), 9804216255164439763),
    (6229607024308594772, ("a", "split"), 1322996248356315952),
    (
        3715256210913178363,
        (16464132155032447031, "chain", 295942921354),
        4870617836987993431,
    ),
    (16578224355811413125, ("split", 0, 0), 14603085485726179175),
    (8952325248751876355, ("block", "", "\xe9"), 13242351134946659668),
    (
        13237284285280021119,
        ("chain", 242651784638868537, 108060554680),
        18013096939699173787,
    ),
    (3711125035504232931, (), 18444719119073480165),
    (13988874541628127113, (0, "\xe9"), 17647519777300407483),
    (2436025523785254731, (8558477736951596486,), 15756347034471162189),
    (15166094838822452376, (799845510024,), 9034397994940270581),
    (13941645736504016983, (), 12601723810007321176),
    (3586959011137130737, ("split", "x y"), 5721293342147692305),
    (15520376631310667997, (1, "", "block"), 1621960404757683249),
    (2031706986332020798, ("split", "split", 280492859621), 2726450867455731779),
    (15012128287371580255, ("x y", 12752786590095675467, "\xe9"), 9176776704899063729),
    (12968925829212515130, ("split", 1, 6370433363923963247, 1), 5413625223412780713),
    (8123533725941688511, (481431256251, "block", 1, 0), 4737115946170961007),
    (
        10340680637572333942,
        (15339521198632182104, "", 12550138233351498062),
        388376758646193453,
    ),
    (6481056776926906408, ("split",), 17078330356573526346),
    (
        8953061111615119243,
        (11624780666777701546, 317158708446044567, "block"),
        3578011177623460064,
    ),
    (
        6779359253182398005,
        (0, "split", 5113902669765949620, "x y"),
        18074314801034333873,
    ),
    (13192810939730283526, (12846926478943661240, "block"), 1687969802628258035),
    (
        6817059091734917858,
        (4555895462165699992, 14335595414548789074, 0, 13681614810167277151),
        12923753473083306931,
    ),
    (599087147657667024, (0,), 16290559475132969999),
    (6492488668536634903, (), 9735805088101777837),
    (1577563038753812373, ("", 1, 11518865502017451896), 4713872596400792604),
    (13953403283959508821, ("",), 14389040325655446946),
    (2529703823806588115, ("split", 780818222071), 5250359181889018138),
    (18015823986248871739, (426939128288, "x y"), 15506738017352205079),
    (15116501880930587125, (), 7434520108770221476),
    (12453873105261916056, (871024568549, 1), 12638685228116277326),
    (17662848028822105179, ("block", 38574225974, "", "\xe9"), 7436491922758484100),
    (5250153298491714041, (10651755234107069022,), 17545713694660865053),
    (
        12414741345480605244,
        (31652634246, 9346902710710003561, "split"),
        6891475551756353874,
    ),
    (14349168524627246724, ("split", "split", "\xe9", "x y"), 16204284295297260658),
    (
        17369280768774645385,
        ("x y", "chain", 0, 1664271883729258901),
        5933809293558759579,
    ),
    (
        403301186803318365,
        (805364292432537483, 5127126837709026283),
        6144261359212961251,
    ),
    (14237725372643440776, (), 9356851175081786134),
    (12439986669850433916, (), 12427259229914056313),
    (8520605649499636282, ("split", 0, 1017231112257, "\xe9"), 12668287492897459614),
    (10235765210827328111, ("", 1), 15336203472336901646),
    (8100210958165142757, (0, "", "", "block"), 14966675554122467709),
    (15268450981094369162, (), 13360018883040547861),
    (15049269520184047502, (13100467653356889740,), 5634965979146082748),
    (3518511242638386933, (0, "split", "chain", 421331508728), 13671697817332756337),
    (13259630418361991308, (3621594441611845219,), 14884173918225493068),
    (372039899240472238, (), 13586557895762677534),
    (17476081724182145540, (), 12325573460698427176),
    (14301906294177032138, (), 3141869372717422303),
    (2354979343950595730, ("", 1, 1, 1032794153089), 1451229652525901174),
    (
        15034806830032910376,
        ("\xe9", "x y", "chain", 159482207276),
        10209492828165798156,
    ),
    (15494269382330506678, ("chain", "", "block", "a"), 5998092495133782874),
    (10203673197716362322, (5753732887491693504, "block", "a"), 9958745696466437649),
    (6494587959425377774, ("split", 1, "block"), 17064619963124840830),
    (17741147331378715192, (448515029844, "", 0), 2925165853813394013),
    (707138503213265746, ("", "a", "a"), 4028779878833018018),
    (
        7523121284953478901,
        (4294959418187692194, 12636920665329845934, "x y"),
        6316924023949959592,
    ),
    (
        11108105583262442347,
        (309017673067392142, 15670754711111558409),
        552701166985912084,
    ),
    (10929331209221158712, (), 7274824938241314689),
    (1990950364208602001, ("block", 350021409327, 0, 0), 5929602444439504774),
    (15234980406916915338, ("split", "split"), 4359955819106092465),
    (15433747245264192165, ("block", "a", 851519139780, "a"), 18152026863702756244),
]
STREAM_TABLE = [
    (0, 6732947494466223425, 1122260254064768529),
    (7, 2142464309927132260, 641495198140048938),
    (18446744073709551615, 10232190476336673080, 5548184431353057564),
]

_MASK = (1 << 64) - 1
_QOI = (QuantityOfInterest("y", "y"),)


def _model(function, fixed=None):
    """Return a one-input model with output ``y`` computed by ``function``."""
    return ProbabilisticModel(
        JointInput((RandomInput("x", Normal(0.0, 1.0)),)),
        function,
        _QOI,
        fixed=fixed or {},
    )


class CacheKeyTypeAndSignTests(unittest.TestCase):
    """W1: a key separates what a model can tell apart."""

    def test_signed_zero_keys_differ(self) -> None:
        """``0.0`` and ``-0.0`` give different keys."""
        self.assertNotEqual(
            EvaluationCache.key({"x": 0.0}), EvaluationCache.key({"x": -0.0})
        )

    def test_bool_int_float_keys_differ(self) -> None:
        """``True``, ``1`` and ``1.0`` give three different keys."""
        keys = [EvaluationCache.key({"x": v}) for v in (True, 1, 1.0)]
        self.assertEqual(len(set(keys)), 3)

    def test_nested_values_are_distinguished(self) -> None:
        """The rule applies inside tuples and frozensets."""
        key = EvaluationCache.key
        self.assertNotEqual(key({"x": (0.0, 1)}), key({"x": (-0.0, 1)}))
        self.assertNotEqual(key({"x": (1, 2)}), key({"x": (1.0, 2)}))
        self.assertNotEqual(key({"x": ((True,),)}), key({"x": ((1,),)}))
        self.assertNotEqual(key({"x": frozenset({1})}), key({"x": frozenset({1.0})}))
        self.assertEqual(key({"x": (0.5, "a")}), key({"x": (0.5, "a")}))

    def test_identical_inputs_hit_in_any_order(self) -> None:
        """Equal mappings give one key regardless of insertion order."""
        key = EvaluationCache.key
        self.assertEqual(key({"a": 0.25, "b": 2}), key({"b": 2, "a": 0.25}))
        hash(key({"a": 0.25, "b": 2}))

    def test_nan_never_hits_and_unhashable_is_not_cached(self) -> None:
        """A NaN or an unhashable value gives no key."""
        nan = float("nan")
        self.assertIsNone(EvaluationCache.key({"x": nan}))
        self.assertIsNone(EvaluationCache.key({"x": (1.0, nan)}))
        self.assertIsNone(EvaluationCache.key({"x": [1.0]}))
        cache = EvaluationCache()
        cache.put(EvaluationCache.key({"x": nan}), {"y": 1.0})
        self.assertEqual(len(cache), 0)

    def test_model_sees_signed_zero_through_the_cache(self) -> None:
        """A model that reads the sign of zero is not served the other sign."""
        calls = []

        def sign(p):
            calls.append(p["x"])
            return {"y": math.copysign(1.0, p["x"])}

        model, cache = _model(sign), EvaluationCache()
        first = model.evaluate([0.0], cache=cache)["y"]
        second = model.evaluate([-0.0], cache=cache)["y"]
        self.assertEqual((first, second), (1.0, -1.0))
        self.assertEqual(cache.hits, 0)
        self.assertEqual(len(calls), 2)

    def test_model_sees_the_type_of_a_fixed_parameter(self) -> None:
        """``True``, ``1`` and ``1.0`` as one fixed parameter all run."""

        def by_type(p):
            if p["mode"] is True:
                return {"y": 10.0}
            return {"y": 20.0 if isinstance(p["mode"], int) else 30.0}

        cache = EvaluationCache()
        seen = [
            _model(by_type, {"mode": mode}).evaluate([0.5], cache=cache)["y"]
            for mode in (True, 1, 1.0)
        ]
        self.assertEqual(seen, [10.0, 20.0, 30.0])

    def test_equal_inputs_still_hit(self) -> None:
        """Bit-identical repeated calls are served from the cache."""
        calls = []
        model = _model(lambda p: calls.append(1) or {"y": p["x"] * 2.0})
        cache = EvaluationCache()
        for _ in range(4):
            model.evaluate([0.3], cache=cache)
        self.assertEqual((len(calls), cache.hits, cache.misses), (1, 3, 1))


class CacheForwardMapIdentityTests(unittest.TestCase):
    """W2: the key carries the identity of the forward callable."""

    def test_two_models_do_not_serve_each_other(self) -> None:
        """``f(x) = x`` and ``f(x) = -x`` keep their own entries."""
        cache = EvaluationCache()
        plus = _model(lambda p: {"y": p["x"]})
        minus = _model(lambda p: {"y": -p["x"]})
        self.assertEqual(plus.evaluate([0.7], cache=cache)["y"], 0.7)
        self.assertEqual(minus.evaluate([0.7], cache=cache)["y"], -0.7)
        self.assertEqual(cache.hits, 0)
        self.assertEqual(plus.evaluate([0.7], cache=cache)["y"], 0.7)
        self.assertEqual(cache.hits, 1)

    def test_batch_path_separates_models(self) -> None:
        """``evaluate_many`` separates models in the same way."""
        cache = EvaluationCache()
        plus = _model(lambda p: {"y": p["x"]})
        minus = _model(lambda p: {"y": -p["x"]})
        a = plus.evaluate_many([[0.7], [0.7]], cache=cache)
        b = minus.evaluate_many([[0.7]], cache=cache)
        self.assertEqual(list(a["y"]), [0.7, 0.7])
        self.assertEqual(list(b["y"]), [-0.7])

    def test_models_wrapping_one_callable_share_entries(self) -> None:
        """The documented use: one callable behind two model objects."""

        def forward(p):
            return {"y": p["x"] + 1.0}

        cache = EvaluationCache()
        _model(forward).evaluate([0.2], cache=cache)
        _model(forward).evaluate([0.2], cache=cache)
        self.assertEqual((cache.hits, cache.misses), (1, 1))

    def test_unhashable_callable_is_not_cached(self) -> None:
        """A callable that cannot be hashed is run every time."""

        class Unhashable:
            __hash__ = None  # type: ignore[assignment]

            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, p):
                self.calls += 1
                return {"y": p["x"]}

        forward = Unhashable()
        cache = EvaluationCache()
        model = _model(forward)
        model.evaluate([0.4], cache=cache)
        model.evaluate([0.4], cache=cache)
        self.assertEqual((forward.calls, cache.hits, len(cache)), (2, 0, 0))

    def test_key_with_owner_and_clear(self) -> None:
        """The owner is part of the key and ``clear`` empties the cache."""

        def one(p):
            return p

        def two(p):
            return p

        key = EvaluationCache.key
        self.assertNotEqual(key({"x": 1.0}, one), key({"x": 1.0}, two))
        self.assertEqual(key({"x": 1.0}, one), key({"x": 1.0}, one))
        self.assertNotEqual(key({"x": 1.0}, one), key({"x": 1.0}))
        cache = EvaluationCache()
        cache.put(key({"x": 1.0}, one), {"y": 1.0})
        cache.clear()
        self.assertEqual((len(cache), cache.hits, cache.misses), (0, 0, 0))


class SeedFoldingTests(unittest.TestCase):
    """W3: integers of 64 bits or more are folded, not truncated."""

    def test_stored_table_below_two_pow_64_is_unchanged(self) -> None:
        """220 (root, path) pairs reproduce the values of the earlier code."""
        self.assertGreaterEqual(len(DERIVE_TABLE), 200)
        for root, path, expected in DERIVE_TABLE:
            self.assertEqual(derive_seed(root, *path), expected, (root, path))

    def test_stored_streams_and_generators_are_unchanged(self) -> None:
        """Child seeds and the first generator outputs are unchanged."""
        for root, child_seed, first in STREAM_TABLE:
            child = RandomStream(root).child("a", 3)
            self.assertEqual(child.seed, child_seed)
            self.assertEqual(child.generator().getrandbits(64), first)

    def test_large_root_does_not_alias_small_root(self) -> None:
        """The reported collisions are gone."""
        self.assertNotEqual(derive_seed(5), derive_seed(5 + 2**64))
        self.assertNotEqual(derive_seed(1, 3), derive_seed(1, 3 + 2**64))
        self.assertNotEqual(
            RandomStream(2**64 + 7).child("a").seed, RandomStream(7).child("a").seed
        )
        units = [f"u{i}" for i in range(60)]
        fractions = {"train": 0.7, "test": 0.3}
        zero = plan_unit_split("s", units, fractions, unit_column="u", root_seed=0)
        big = plan_unit_split("s", units, fractions, unit_column="u", root_seed=2**64)
        self.assertNotEqual(zero.parts, big.parts)

    def test_limb_folding_cannot_be_confused_with_a_path(self) -> None:
        """A wide integer differs from the path made of its limbs."""
        rng = random.Random(7)
        for _ in range(3000):
            low, high = (
                rng.getrandbits(64),
                rng.getrandbits(rng.choice([1, 20, 64])) | 1,
            )
            wide = low + (high << 64)
            seed = derive_seed(wide)
            self.assertNotEqual(seed, derive_seed(low, high))
            self.assertNotEqual(seed, derive_seed(low))
            self.assertNotEqual(seed, derive_seed(low + (high << 64) + (1 << 128)))
            k = rng.getrandbits(64)
            self.assertNotEqual(derive_seed(1, k), derive_seed(1, k + 2**64))
            kk = low + (high << 64)
            self.assertNotEqual(derive_seed(1, kk), derive_seed(1, kk + 2**64))
            self.assertNotEqual(
                derive_seed(1, kk), derive_seed(1, kk & _MASK, kk >> 64)
            )
            self.assertNotEqual(derive_seed(1, kk), derive_seed(1, kk & _MASK))

    def test_limb_count_matters(self) -> None:
        """Zero high limbs of different numbers cannot collide."""
        values = [2**64, 2**128, 2**192, 2**64 + 2**128]
        self.assertEqual(len({derive_seed(v) for v in values}), len(values))

    def test_twenty_thousand_wide_integers_give_distinct_seeds(self) -> None:
        """Integers of 65 to 200 bits all give different seeds."""
        rng = random.Random(11)
        wide = {rng.getrandbits(rng.randint(65, 200)) | (1 << 64) for _ in range(20000)}
        wide = {w for w in wide if w >= 2**64}
        self.assertGreater(len(wide), 19990)
        as_root = {derive_seed(w) for w in wide}
        as_key = {derive_seed(1, w) for w in wide}
        self.assertEqual(len(as_root), len(wide))
        self.assertEqual(len(as_key), len(wide))

    def test_wide_seed_is_deterministic_and_bounded(self) -> None:
        """A wide root gives a repeatable 64-bit seed."""
        value = derive_seed(2**127 + 12345, "a", 2**80)
        self.assertEqual(value, derive_seed(2**127 + 12345, "a", 2**80))
        self.assertTrue(0 <= value <= _MASK)
        self.assertEqual(RandomStream(2**100).child("k").seed, derive_seed(2**100, "k"))

    def test_invalid_seeds_stay_refused(self) -> None:
        """Negative, bool and float seeds and keys are refused as before."""
        with self.assertRaises(ValueError):
            derive_seed(-1)
        with self.assertRaises(ValueError):
            derive_seed(1, -(2**70))
        with self.assertRaises(TypeError):
            derive_seed(True)
        with self.assertRaises(TypeError):
            derive_seed(1, 1.0)
        with self.assertRaises(TypeError):
            resolve_stream(1.0)
        with self.assertRaises(TypeError):
            resolve_stream(True)
        with self.assertRaises(ValueError):
            RandomStream(-5)


def _flaky_study(repetitions: int = 200):
    """Run a study in which one method fails when its mean is small."""
    protocol = StudyProtocol(
        "aim", ("m",), "mean", ("good", "flaky"), ("bias",), repetitions, 1, "good"
    )
    mechanism = DataGeneratingMechanism(
        "m", lambda g: [g.gauss(0.0, 1.0) for _ in range(10)], 0.0
    )

    def good(data):
        return MethodOutput(sum(data) / len(data))

    def flaky(data):
        mean = sum(data) / len(data)
        if mean < 0.2:
            raise RuntimeError("no convergence")
        return MethodOutput(mean)

    return run_simulation_study(
        protocol, [mechanism], [Method("good", good), Method("flaky", flaky)]
    )


class PrecisionComparisonCaveatTests(unittest.TestCase):
    """W4: a paired comparison reports the repetitions it lost."""

    def test_counts_and_warning(self) -> None:
        """The counts are reported and a warning states the condition."""
        study = _flaky_study()
        failures = study.performance("m", "flaky").failures
        self.assertGreater(failures, 100)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = study.compare_precision("m", "flaky", "good")
        self.assertEqual(result.repetitions, 200)
        self.assertEqual(result.method_failures, failures)
        self.assertEqual(result.reference_failures, 0)
        self.assertEqual(result.pairs, 200 - failures)
        messages = [
            str(w.message) for w in caught if issubclass(w.category, UserWarning)
        ]
        self.assertEqual(len(messages), 1, messages)
        self.assertIn(str(failures), messages[0])
        self.assertIn("conditional", messages[0])

    def test_reference_failures_are_counted(self) -> None:
        """Failures of the reference are reported in their own field."""
        study = _flaky_study()
        failures = study.performance("m", "flaky").failures
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = study.compare_precision("m", "good", "flaky")
        self.assertEqual(result.method_failures, 0)
        self.assertEqual(result.reference_failures, failures)

    def test_no_warning_without_losses(self) -> None:
        """A comparison with every repetition paired is silent."""
        protocol = StudyProtocol(
            "aim", ("m",), "mean", ("a", "b"), ("bias",), 50, 2, "a"
        )
        mechanism = DataGeneratingMechanism(
            "m", lambda g: [g.gauss(0.0, 1.0) for _ in range(10)], 0.0
        )
        study = run_simulation_study(
            protocol,
            [mechanism],
            [
                Method("a", lambda d: MethodOutput(sum(d) / len(d))),
                Method("b", lambda d: MethodOutput(sorted(d)[len(d) // 2])),
            ],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = study.compare_precision("m", "b", "a")
        self.assertEqual(result.pairs, result.repetitions)
        self.assertEqual((result.method_failures, result.reference_failures), (0, 0))

    def test_render_notes_conditional_measures(self) -> None:
        """The performance table carries a line about failing methods."""
        text = _flaky_study().render()
        self.assertIn("conditional on success", text)
        protocol = StudyProtocol(
            "aim", ("m",), "mean", ("a", "b"), ("bias",), 30, 2, "a"
        )
        mechanism = DataGeneratingMechanism(
            "m", lambda g: [g.gauss(0.0, 1.0) for _ in range(10)], 0.0
        )
        clean = run_simulation_study(
            protocol,
            [mechanism],
            [
                Method("a", lambda d: MethodOutput(sum(d) / len(d))),
                Method("b", lambda d: MethodOutput(sorted(d)[0])),
            ],
        )
        self.assertNotIn("conditional on success", clean.render())


def _batch(**changes):
    """Return a small valid batch, optionally with fields replaced."""
    fields = dict(
        batch_id="b",
        observation_ids=("o0", "o1"),
        values=(1.0, 2.0),
        units=("m", "m"),
        source_ids=((), ()),
        censored=(False, False),
    )
    fields.update(changes)
    return ObservationBatch(**fields)


def _records():
    """Return one valid record of each loadable class."""
    return {
        ObservationBatch: _batch(),
        ResultEvidence: ResultEvidence("r", "m", "k"),
        DesignCandidate: DesignCandidate("c", {"a": 1.0}),
    }


class StrictRecordLoadingTests(unittest.TestCase):
    """W5: loaders refuse unknown and missing fields."""

    def test_unknown_top_level_field_is_refused(self) -> None:
        """An extra field names itself and the record type."""
        for cls, record in _records().items():
            doc = json.loads(record.canonical_json())
            doc["extra_field"] = "x"
            with self.assertRaises(ValueError) as caught:
                cls.from_json(json.dumps(doc))
            self.assertIn("extra_field", str(caught.exception))
            self.assertIn(cls.__name__, str(caught.exception))

    def test_missing_field_is_a_value_error(self) -> None:
        """A missing field is named, not a bare ``KeyError``."""
        for cls, record in _records().items():
            base = json.loads(record.canonical_json())
            for name in [k for k in base if k not in ("kind", "schema_version")]:
                doc = dict(base)
                del doc[name]
                with self.assertRaises(ValueError) as caught:
                    cls.from_json(json.dumps(doc))
                self.assertNotIsInstance(caught.exception, KeyError)
                self.assertIn(name, str(caught.exception))

    def test_schema_version_is_checked_first(self) -> None:
        """A wrong version is reported even when a field is also wrong."""
        doc = json.loads(_batch().canonical_json())
        doc["schema_version"] = 2
        doc["extra_field"] = 1
        with self.assertRaisesRegex(ValueError, "schema version"):
            ObservationBatch.from_json(json.dumps(doc))

    def test_valid_records_still_round_trip(self) -> None:
        """Loading what was written is unchanged."""
        for cls, record in _records().items():
            self.assertEqual(cls.from_json(record.canonical_json()), record)

    def _campaign_document(self) -> dict:
        """Return the saved record of a short campaign."""
        campaign = ExperimentCampaign(
            "t", objective={}, seed=1, budget=CampaignBudget(evaluations=100)
        )
        campaign.charge(evaluations=10, label="a")
        campaign.charge(evaluations=20, label="b")
        return json.loads(campaign.to_json())

    def test_campaign_unknown_top_level_field_is_refused(self) -> None:
        """An extra top-level field of a saved campaign is refused."""
        doc = self._campaign_document()
        doc["extra_top"] = "x"
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(doc))
        self.assertIn("extra_top", str(caught.exception))

    def test_campaign_unknown_event_field_is_refused(self) -> None:
        """An extra field inside a later event is refused."""
        doc = self._campaign_document()
        doc["events"][-1]["extra"] = "x"
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(doc))
        self.assertIn("extra", str(caught.exception))

    def test_campaign_missing_top_level_field_is_named(self) -> None:
        """A missing top-level field is named."""
        doc = self._campaign_document()
        del doc["head_sha256"]
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(doc))
        self.assertIn("head_sha256", str(caught.exception))

    def test_campaign_round_trip_is_unchanged(self) -> None:
        """A clean record resumes."""
        doc = self._campaign_document()
        resumed = ExperimentCampaign.from_json(json.dumps(doc))
        self.assertEqual(resumed.ledger().evaluations, 30)


class ExactIntegerValueTests(unittest.TestCase):
    """W6: an integer that is not a double is not rounded."""

    def test_inexact_integer_is_refused(self) -> None:
        """``2**53 + 1`` names the entry."""
        with self.assertRaises(ValueError) as caught:
            _batch(values=(1.0, 2**53 + 1))
        self.assertIn("values", str(caught.exception))
        self.assertIn("o1", str(caught.exception))
        with self.assertRaises(ValueError):
            _batch(values=(-(2**53) - 1, 2.0))
        with self.assertRaises(ValueError):
            _batch(values=(10**400, 2.0))

    def test_exact_integers_keep_working(self) -> None:
        """Integers that a double holds exactly are accepted."""
        batch = _batch(values=(2**53, 2**60))
        self.assertEqual(batch.values, (9007199254740992.0, 2.0**60))
        self.assertEqual(_batch(values=(3, -7)).values, (3.0, -7.0))


if __name__ == "__main__":
    unittest.main()
