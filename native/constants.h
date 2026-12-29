/* Numbers that the special functions look up. tools/kernel_tables.py writes them from
 * the Python modules that own them. Do not change them here. */
#ifndef UNCERTIS_CONSTANTS_H
#define UNCERTIS_CONSTANTS_H

/* log(k / 64) for k = 45 .. 91, as a double and its rounding error */
static const double log_of_64ths[47][2] = {
    {
     -0x1.68ac83e9c6a14p-2, -0x1.a64eadd78680ep-58,
    },
    {
     -0x1.522ae0738a3d8p-2, 0x1.8f7e9b3883d73p-57,
    },
    {
     -0x1.3c25277333184p-2, 0x1.2ad27e50973f1p-56,
    },
    {
     -0x1.269621134db92p-2, -0x1.e0efadd9eb585p-56,
    },
    {
     -0x1.1178e8227e47cp-2, 0x1.0e63a5eff6cf0p-57,
    },
    {
     -0x1.f991c6cb3b379p-3, -0x1.f665066fc1798p-57,
    },
    {
     -0x1.d1037f2655e7bp-3, -0x1.606292426e2d2p-57,
    },
    {
     -0x1.a93ed3c8ad9e3p-3, -0x1.bcafa9debbfc1p-57,
    },
    {
     -0x1.823c16551a3c2p-3, 0x1.1232ce70921a0p-57,
    },
    {
     -0x1.5bf406b543db2p-3, 0x1.1f5b44be21fdap-61,
    },
    {
     -0x1.365fcb0159016p-3, -0x1.7d411a5be1111p-58,
    },
    {
     -0x1.1178e8227e47cp-3, 0x1.0e63a5efc7459p-58,
    },
    {
     -0x1.da727638446a2p-4, -0x1.401fa71785d25p-58,
    },
    {
     -0x1.9335e5d594989p-4, 0x1.478a856ffd3d9p-58,
    },
    {
     -0x1.4d3115d207eacp-4, -0x1.769f42c7d39afp-58,
    },
    {
     -0x1.08598b59e3a07p-4, 0x1.dd70098fddfcbp-58,
    },
    {
     -0x1.894aa149fb343p-5, -0x1.a8be976742af9p-60,
    },
    {
     -0x1.0415d89e74444p-5, -0x1.c05cf1d7f2c63p-59,
    },
    {
     -0x1.0205658935847p-6, -0x1.27c8e842aa4edp-60,
    },
    {
     -0x1.3e1ae0b902753p-92, 0x1.e5095ae76cea3p-146,
    },
    {
     0x1.fc0a8b0fc03e4p-7, -0x1.83092c5e6438dp-62,
    },
    {
     0x1.f829b0e783300p-6, 0x1.33e3f04de6200p-60,
    },
    {
     0x1.77458f632dcfcp-5, 0x1.18d3ca8717bfep-59,
    },
    {
     0x1.f0a30c01162a6p-5, 0x1.85f325c51cf3dp-59,
    },
    {
     0x1.341d7961bd1d1p-4, -0x1.b599f2280f2f4p-58,
    },
    {
     0x1.6f0d28ae56b4cp-4, -0x1.906d99189a58ap-58,
    },
    {
     0x1.a926d3a4ad563p-4, 0x1.942f48aa1d426p-58,
    },
    {
     0x1.e27076e2af2e6p-4, -0x1.6157800337037p-60,
    },
    {
     0x1.0d77e7cd08e59p-3, 0x1.9a5dc5e8d52bep-57,
    },
    {
     0x1.29552f81ff523p-3, 0x1.301771c3e1bd7p-57,
    },
    {
     0x1.44d2b6ccb7d1ep-3, 0x1.9f4f6543be2f4p-57,
    },
    {
     0x1.5ff3070a793d4p-3, -0x1.bc60efb017d2ep-58,
    },
    {
     0x1.7ab890210d909p-3, 0x1.be36b2d5fc0eep-59,
    },
    {
     0x1.9525a9cf456b4p-3, 0x1.d904c1d4b3d43p-57,
    },
    {
     0x1.af3c94e80bff3p-3, -0x1.398cff368b3afp-58,
    },
    {
     0x1.c8ff7c79a9a22p-3, -0x1.4f689f8455410p-57,
    },
    {
     0x1.e27076e2af2e6p-3, -0x1.6157800278ddap-59,
    },
    {
     0x1.fb9186d5e3e2bp-3, -0x1.caaae64f48bcfp-57,
    },
    {
     0x1.0a324e27390e3p-2, 0x1.7dcfde804e8d9p-56,
    },
    {
     0x1.1675cababa60ep-2, 0x1.ce63eab634b85p-61,
    },
    {
     0x1.22941fbcf7966p-2, -0x1.76f5eb09765ecp-56,
    },
    {
     0x1.2e8e2bae11d31p-2, -0x1.8f4cdb960012ep-56,
    },
    {
     0x1.3a64c556945eap-2, -0x1.c686519484e3dp-57,
    },
    {
     0x1.4618bc21c5ec2p-2, 0x1.f42decdeb5ebcp-56,
    },
    {
     0x1.51aad872df82dp-2, 0x1.3927ac19696d0p-59,
    },
    {
     0x1.5d1bdbf5809cap-2, 0x1.4236383db1c7cp-56,
    },
    {
     0x1.686c81e9b14afp-2, -0x1.ddea0f7f81ffep-57,
    },
};

/* Coefficients of eta^p in c_k(eta): a row for each p, a column for each k */
static const double temme[26][13] = {
    {
     -0x1.5555555555555p-2, -0x1.e573ac901e574p-10, 0x1.0ee643b990ee6p-8,
     0x1.547d93b34e2b6p-11, -0x1.c3e0b02da7bf9p-11, -0x1.6128ac5a4fa71p-12,
     0x1.168ef1b0931c8p-11, 0x1.691879c01efb4p-12, -0x1.5629b3187b744p-11,
     -0x1.38dff1cc96982p-11, 0x1.5d4ae684527bfp-10, 0x1.9e1dba8ec5904p-10,
     -0x1.0ae56a5daa127p-8,
    },
    {
     0x1.5555555555555p-4, -0x1.c71c71c71c71cp-9, -0x1.5f7268edab4c8p-9,
     0x1.e13ce465fa859p-13, 0x1.9b0ff6874f2c4p-11, -0x1.247604839c038p-14,
     -0x1.36773bdb97b48p-11, 0x1.b1d75d3346711p-15, 0x1.b8239c670e690p-11,
     -0x1.2e31f9b7913eap-14, -0x1.f5dbcaf756cdep-10, 0x1.54d241144693fp-13,
     0x1.a3a699f4a401bp-8,
    },
    {
     -0x1.e573ac901e574p-7, 0x1.5ac056b015ac0p-9, 0x1.948b0fcd6e9e0p-11,
     -0x1.ebfb188b7ca00p-12, -0x1.3999a85a4237ap-12, 0x1.22be87360ef1fp-12,
     0x1.1c0950d3ecb9dp-12, -0x1.5f3385098cebfp-12, -0x1.cb967b4446107p-12,
     0x1.63969bb825829p-11, 0x1.22b37f1b46951p-10, -0x1.0e7245b5e0240p-9,
     -0x1.08d50006f5e0ep-8,
    },
    {
     0x1.2f684bda12f68p-10, -0x1.0394f6f09e723p-10, 0x1.0db20a88f4696p-19,
     0x1.18b9b5bf2d984p-12, -0x1.88f2ae1def9d0p-20, -0x1.a2042c5148e27p-13,
     0x1.a8411da6cab49p-21, 0x1.26eeb5ece1d9fp-12, -0x1.762676b30cfd6p-21,
     -0x1.4f9f2582dd0a5p-11, 0x1.0a9ef61e90004p-20, 0x1.185be08721041p-9,
     -0x1.25187cdea1eeap-19,
    },
    {
     0x1.71de3a556c734p-12, 0x1.af83440e53dbcp-13, -0x1.c253efaa1a932p-14,
     -0x1.3d2a3a29b5d9dp-14, 0x1.16908b48ce058p-14, 0x1.1d1e9cb24760bp-14,
     -0x1.5600945495b37p-14, -0x1.cc642787368cep-14, 0x1.5d1157082916dp-13,
     0x1.22fb20c28e8a0p-12, -0x1.0aba998a532bfp-11, -0x1.08fd64cc4d9d6p-10,
     0x1.1cf4d14eb1812p-9,
    },
    {
     -0x1.76e06fec7273bp-13, -0x1.af83440e53dbcp-22, 0x1.bbf43daf4fe53p-15,
     -0x1.0152a1871f27ap-22, -0x1.4ce3fd902bcadp-15, 0x1.30bdcf208080ep-23,
     0x1.d6bdf83130dc1p-15, -0x1.119c70312e0a2p-23, -0x1.0c16fcea7ddb2p-13,
     0x1.86c71c8cebf16p-23, 0x1.c01c0b52c3345p-12, -0x1.ac8f35a61360fp-22,
     -0x1.0237b58c76530p-9,
    },
    {
     0x1.48c5892f7cd83p-15, -0x1.2fa4ae89e5af0p-16, -0x1.ac2d05890f2c3p-17,
     0x1.73df462204ef4p-17, 0x1.7db4c02846e81p-17, -0x1.c823fc1b3cc36p-17,
     -0x1.3382f4cf48618p-16, 0x1.d179830b113abp-16, 0x1.84637d3f583cdp-15,
     -0x1.63a803aebc9b7p-14, -0x1.618e482f9d229p-13, 0x1.7bf3a7a227118p-12,
     0x1.b647f0b161ed3p-11,
    },
    {
     -0x1.255370652afc1p-19, 0x1.00a9cabd6b83ep-17, 0x1.26154ae39151dp-25,
     -0x1.7cd6f27b3f020p-18, 0x1.13b3c5b7cb45ep-32, 0x1.0d0e229150428p-17,
     -0x1.a74243fa27729p-29, -0x1.3269164e3e304p-16, 0x1.3937992ec9b02p-28,
     0x1.00120036172b0p-14, -0x1.1759e6f571329p-27, -0x1.271c35d1a742ap-12,
     0x1.4e11fb9ab4d6ep-26,
    },
    {
     -0x1.f1b22f594c6b5p-20, -0x1.b0bdfcc629cbap-20, 0x1.7058929663937p-20,
     0x1.7e0201539310ep-20, -0x1.c71c074985d3fp-20, -0x1.338eb19652fd9p-19,
     0x1.d115d4f5dcc68p-19, 0x1.8467d794bd7f2p-18, -0x1.6384af9ac219dp-17,
     -0x1.618fcc48d37bcp-16, 0x1.7bdf837b4e130p-15, 0x1.b648cb8b91d61p-14,
     -0x1.0e5103ef55b59p-12,
    },
    {
     0x1.bd6d21e4b4109p-21, 0x1.3f59230a8357cp-28, -0x1.522cb05171911p-21,
     -0x1.ea23269c140a7p-36, 0x1.de37d9f09164cp-21, -0x1.659cfde0bb2ebp-32,
     -0x1.10587854fcb37p-19, 0x1.0f82da50cdaeep-31, 0x1.c738f198ab550p-18,
     -0x1.e7018e8be3330p-31, -0x1.0650f761692a2p-15, 0x1.23870b487d429p-29,
     0x1.8eab17b1a5667p-13,
    },
    {
     -0x1.7b5f9a2d0465cp-23, 0x1.280f2cde3f847p-23, 0x1.32ac81c15d3d7p-23,
     -0x1.6c2dcffbefeefp-23, -0x1.ec676cf33153cp-23, 0x1.741504e5c87c2p-22,
     0x1.36c8903447d35p-21, -0x1.1c6acec59f442p-20, -0x1.1adec9530a7adp-19,
     0x1.2fe63d892e1a9p-18, 0x1.5ea3af60786b1p-17, -0x1.b081c1069b36ap-16,
     -0x1.1bf09035d225dp-14,
    },
    {
     0x1.ccf5ceb7f0d9fp-28, -0x1.ee23d0cba8aeep-25, -0x1.c24bd0e740a6cp-33,
     0x1.5bde8ef4c4dc7p-24, 0x1.041515bab6adap-35, -0x1.8c267becd0c0fp-23,
     0x1.074e709bf4b8bp-42, 0x1.4b12ad51452d5p-21, -0x1.2ed3c124b7492p-36,
     -0x1.7d8d3a891d8bap-19, 0x1.aa0a6ef89a12ap-35, 0x1.21f0d8e42b54dp-16,
     -0x1.3d8d849a65517p-33,
    },
    {
     0x1.6097d55c37c1cp-27, 0x1.9aa7a30de114cp-27, -0x1.e437343a46f5dp-27,
     -0x1.4853ced169327p-26, 0x1.efe94304ac16bp-26, 0x1.9e630225a095bp-25,
     -0x1.7b2f7de505322p-24, -0x1.7929779607d63p-23, 0x1.952f970ac9b03p-22,
     0x1.d3850f27b27e8p-21, -0x1.205588c7220b7p-19, -0x1.7a962022d07b2p-18,
     0x1.079cba3747641p-16,
    },
    {
     -0x1.2d2197c7a2faap-28, -0x1.349fbca3a377bp-36, 0x1.ac0d455e25360p-28,
     0x1.50c3f0dd501ebp-39, -0x1.e78e449f4e3bep-27, -0x1.4411c5ac40e35p-46,
     0x1.9778c6d79bcc1p-25, -0x1.6d32eed259534p-40, -0x1.d599e3b2187a2p-23,
     0x1.03901807110d2p-38, 0x1.64d9971a80133p-20, -0x1.83e23f727e2fep-37,
     -0x1.59bec2daecc92p-17,
    },
    {
     0x1.f6e66d24d5c8ap-31, -0x1.1564ecff73d58p-30, -0x1.77c5829460139p-30,
     0x1.1b66a39794ba9p-29, 0x1.d9a9f1a8b7696p-29, -0x1.b15bbf334c8c3p-28,
     -0x1.af0ea334cc20ep-27, 0x1.cf11fbdf49e99p-26, 0x1.0b282393d4893p-24,
     -0x1.49865a9b6fd04p-23, -0x1.b0abf52fc4d58p-22, 0x1.2d456933154b0p-20,
     0x1.bb865dacf43bap-19,
    },
    {
     -0x1.c0d9b6edf2b0bp-36, 0x1.c9b434bf3c34ep-32, 0x1.0962774f638bbp-40,
     -0x1.040c53b2491f0p-30, -0x1.033ba70791e5ep-42, 0x1.b2a3adb58623dp-29,
     0x1.858ba968e7d04p-44, -0x1.f4e88c5d1cae1p-27, 0x1.7c54ec550bd4bp-51,
     0x1.7ca3da4d350cep-24, -0x1.8b97eb7553f43p-43, -0x1.70cb7c2ec0c52p-21,
     0x1.c166cf2213dbep-41,
    },
    {
     -0x1.0070a87340428p-34, -0x1.78a5056f8ce45p-34, 0x1.1b1056c188672p-33,
     0x1.d9b15465daec1p-33, -0x1.b14f212618752p-32, -0x1.af0f32d677057p-31,
     0x1.cf0f99fa070bcp-30, 0x1.0b2830e4dfce1p-28, -0x1.4985ee872fc56p-27,
     -0x1.b0abf9d310d85p-26, 0x1.2d454a640f7f8p-24, 0x1.bb865efbb7c49p-23,
     -0x1.581f5664ec1e3p-21,
    },
    {
     0x1.ac9475c463659p-36, 0x1.113e3a466db9ep-44, -0x1.e9778dbc61371p-35,
     -0x1.f46057e1c9d1fp-47, 0x1.9911dbca7ce93p-33, 0x1.762c060bd9bdap-48,
     -0x1.d77155071f99bp-31, -0x1.65f59322ddf56p-55, 0x1.663fd6d84752ep-28,
     -0x1.706d644652279p-47, -0x1.5b19dcac0a663p-25, 0x1.a4c4ee6f7598ap-45,
     0x1.a1a0baff44abep-22,
    },
    {
     -0x1.61ca701fd754ap-38, 0x1.f8041c5540ea2p-38, 0x1.a55da34225759p-37,
     -0x1.812d3d94d533bp-36, -0x1.7f2fac5e22aaep-35, 0x1.9b9c5831849dcp-34,
     0x1.daf3327a51b54p-33, -0x1.24e8da0f96246p-31, -0x1.80990f0dfb26ap-30,
     0x1.0bcbd16605be3p-28, 0x1.8a3e9b486f0dbp-27, -0x1.31e2f7c2057ddp-25,
     -0x1.f3011553e9943p-24,
    },
    {
     0x1.ef98008f5eec2p-44, -0x1.9ccf2fab4608bp-39, -0x1.2c681309d6007p-48,
     0x1.587d7a7c1a668p-37, 0x1.7088090f49aabp-50, -0x1.8d0152b8692bap-35,
     -0x1.b6df73b581619p-51, 0x1.2daf0a8add2abp-32, 0x1.36412c0552a81p-51,
     -0x1.244bad2fffd4fp-29, 0x1.24830817ba66fp-58, 0x1.5fafc6207f6cep-26,
     -0x1.95f1e554e1faap-49,
    },
    {
     0x1.7ba0759769d7cp-42, 0x1.519580a10cd82p-41, -0x1.33f39f65c6eeep-40,
     -0x1.328e9df2eb8b6p-39, 0x1.49465337812c4p-38, 0x1.7bf5ea6674b5fp-37,
     -0x1.d4a717ac2b965p-36, -0x1.33ada96417614p-34, 0x1.ac79309fc7363p-33,
     0x1.3b6549adcccb6p-31, -0x1.e96b1d57d29c3p-30, -0x1.8f34113f0801ap-28,
     0x1.55806ce2925ddp-26,
    },
    {
     -0x1.3989bebb193c0p-43, -0x1.f3b7a5dcd1851p-53, 0x1.0675f56b95f3bp-41,
     0x1.1e54cdbaa3443p-54, -0x1.2e7ac3cc20208p-39, -0x1.51bfdafa33430p-55,
     0x1.cbb55e3e29ba5p-37, 0x1.ddc4a629af677p-56, -0x1.bd671f048b194p-34,
     -0x1.bdbb7a0bc6b54p-63, 0x1.0bf3a2f6afa8ap-30, -0x1.3353e1d7f8940p-53,
     -0x1.87f75dac1bcf1p-27,
    },
    {
     0x1.0104fc4369a3cp-45, -0x1.c068b448455eap-45, -0x1.be16182b001e8p-44,
     0x1.def3f46a086e5p-43, 0x1.14577d11fe2b7p-41, -0x1.54d6b090f18dbp-40,
     -0x1.bf888fe9ca81cp-39, 0x1.379df6a52f424p-37, 0x1.cac1ee5de78aap-36,
     -0x1.63f0cfd72ae16p-34, -0x1.22546bbf739c6p-32, 0x1.f0bacd0370f00p-31,
     0x1.bcb20d29db62ep-29,
    },
    {
     -0x1.283fe7950ad7bp-51, 0x1.6d8a9ef5c1827p-46, 0x1.5d3b42a398b8fp-56,
     -0x1.a4d8ed36b49dcp-44, -0x1.d3b49b9fd2152p-58, 0x1.3fcc249cb50d9p-41,
     0x1.5b9bd2acc211fp-58, -0x1.35d870109f334p-38, -0x1.779b4a6572e09p-58,
     0x1.74cd688c73fedp-35, 0x1.ab9618d3701bep-58, -0x1.10ac14ad52ebap-31,
     0x1.8a682f4d9b20fp-65,
    },
    {
     -0x1.1ca914d71a27cp-49, -0x1.29b03783db2a2p-48, 0x1.3f2fe637bc2b8p-47,
     0x1.7075e8dcfddd0p-46, -0x1.c6716fd28d001p-45, -0x1.2a5b16d7de31ep-43,
     0x1.9f7d14e8f487bp-42, 0x1.31d6a00ba6216p-40, -0x1.da96613f7775ap-39,
     -0x1.831b3a872b283p-37, 0x1.4b273207b9023p-35, 0x1.2876b3785de06p-33,
     -0x1.153438ee8db49p-31,
    },
    {
     0x1.d2e7d5ca48b90p-51, 0x1.e9264affa1c17p-61, -0x1.0d569dc447d0dp-48,
     -0x1.30e688d049a13p-62, 0x1.995726136c279p-46, 0x1.c052d3f8d9cf2p-63,
     -0x1.8c9a273f28bfdp-43, -0x1.e34966074293dp-63, 0x1.dd2fe1a9f72fdp-40,
     0x1.13675e4028b10p-62, -0x1.5d05392428ca3p-36, -0x1.f8d746c9bc532p-70,
     0x1.3101dac64b484p-32,
    },
};

/* zeta(k) for k = 2 .. 21 */
static const double zeta[20] = {
    0x1.a51a6625307d3p+0,
    0x1.33ba004f00621p+0,
    0x1.151322ac7d848p+0,
    0x1.097418eca7ccep+0,
    0x1.0470984c09245p+0,
    0x1.02232da14cf39p+0,
    0x1.010b36af86397p+0,
    0x1.00839f3d816b5p+0,
    0x1.00412e33a5bb9p+0,
    0x1.0020631be48b3p+0,
    0x1.001020a5b2cd3p+0,
    0x1.00080ac9d08bcp+0,
    0x1.00040392bcad4p+0,
    0x1.0002012f797e2p+0,
    0x1.00010064cdeb2p+0,
    0x1.00008021839b4p+0,
    0x1.0000400b2654ep+0,
    0x1.00002003b611fp+0,
    0x1.000010013c594p+0,
    0x1.00000800695d6p+0,
};

#endif
