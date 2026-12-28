#include "xcal/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <queue>
#include <utility>

namespace xcal {

namespace {

// ============================================================================
// 1. Zero-Dependency Exact Unicode 15/16 Category Table (100% parity with
//    `llama.cpp` `unicode-data.cpp` across all 1,114,112 codepoints 0..0x10FFFF)
//    Packed entry: `(start_codepoint << 3) | cat3` where:
//      bit 0 (0x1): \p{L} (Letter)
//      bit 1 (0x2): \p{M} (Accent / Combining Mark)
//      bit 2 (0x4): \p{N} (Number)
// ============================================================================

inline constexpr uint8_t kCatLetter = 0x01U;
inline constexpr uint8_t kCatMark = 0x02U;
inline constexpr uint8_t kCatNumber = 0x04U;
inline constexpr uint8_t kCatWhitespace = 0x08U;
inline constexpr uint8_t kCatValid = 0x80U;

inline constexpr std::array<uint32_t, 1903> kUnicodeLmnRanges = {
    0x000000U, 0x000184U, 0x0001D0U, 0x000209U, 0x0002D8U, 0x000309U, 0x0003D8U, 0x000551U, 0x000558U, 0x000594U, 0x0005A0U, 0x0005A9U,
    0x0005B0U, 0x0005CCU, 0x0005D1U, 0x0005D8U, 0x0005E4U, 0x0005F8U, 0x000601U, 0x0006B8U, 0x0006C1U, 0x0007B8U, 0x0007C1U, 0x001610U,
    0x001631U, 0x001690U, 0x001701U, 0x001728U, 0x001761U, 0x001768U, 0x001771U, 0x001778U, 0x001802U, 0x001B81U, 0x001BA8U, 0x001BB1U,
    0x001BC0U, 0x001BD1U, 0x001BF0U, 0x001BF9U, 0x001C00U, 0x001C31U, 0x001C38U, 0x001C41U, 0x001C58U, 0x001C61U, 0x001C68U, 0x001C71U,
    0x001D10U, 0x001D19U, 0x001FB0U, 0x001FB9U, 0x002410U, 0x00241AU, 0x002451U, 0x002980U, 0x002989U, 0x002AB8U, 0x002AC9U, 0x002AD0U,
    0x002B01U, 0x002C48U, 0x002C8AU, 0x002DF0U, 0x002DFAU, 0x002E00U, 0x002E0AU, 0x002E18U, 0x002E22U, 0x002E30U, 0x002E3AU, 0x002E40U,
    0x002E81U, 0x002F58U, 0x002F79U, 0x002F98U, 0x003082U, 0x0030D8U, 0x003101U, 0x00325AU, 0x003304U, 0x003350U, 0x003371U, 0x003382U,
    0x003389U, 0x0036A0U, 0x0036A9U, 0x0036B2U, 0x0036E8U, 0x0036FAU, 0x003729U, 0x00373AU, 0x003748U, 0x003752U, 0x003771U, 0x003784U,
    0x0037D1U, 0x0037E8U, 0x0037F9U, 0x003800U, 0x003881U, 0x00388AU, 0x003891U, 0x003982U, 0x003A58U, 0x003A69U, 0x003D32U, 0x003D89U,
    0x003D90U, 0x003E04U, 0x003E51U, 0x003F5AU, 0x003FA1U, 0x003FB0U, 0x003FD1U, 0x003FD8U, 0x003FEAU, 0x003FF0U, 0x004001U, 0x0040B2U,
    0x0040D1U, 0x0040DAU, 0x004121U, 0x00412AU, 0x004141U, 0x00414AU, 0x004170U, 0x004201U, 0x0042CAU, 0x0042E0U, 0x004301U, 0x004358U,
    0x004381U, 0x004440U, 0x004449U, 0x004478U, 0x0044C2U, 0x004501U, 0x004652U, 0x004710U, 0x00471AU, 0x004821U, 0x0049D2U, 0x0049E9U,
    0x0049F2U, 0x004A81U, 0x004A8AU, 0x004AC1U, 0x004B12U, 0x004B20U, 0x004B34U, 0x004B80U, 0x004B89U, 0x004C0AU, 0x004C20U, 0x004C29U,
    0x004C68U, 0x004C79U, 0x004C88U, 0x004C99U, 0x004D48U, 0x004D51U, 0x004D88U, 0x004D91U, 0x004D98U, 0x004DB1U, 0x004DD0U, 0x004DE2U,
    0x004DE9U, 0x004DF2U, 0x004E28U, 0x004E3AU, 0x004E48U, 0x004E5AU, 0x004E71U, 0x004E78U, 0x004EBAU, 0x004EC0U, 0x004EE1U, 0x004EF0U,
    0x004EF9U, 0x004F12U, 0x004F20U, 0x004F34U, 0x004F81U, 0x004F90U, 0x004FA4U, 0x004FD0U, 0x004FE1U, 0x004FE8U, 0x004FF2U, 0x004FF8U,
    0x00500AU, 0x005020U, 0x005029U, 0x005058U, 0x005079U, 0x005088U, 0x005099U, 0x005148U, 0x005151U, 0x005188U, 0x005191U, 0x0051A0U,
    0x0051A9U, 0x0051B8U, 0x0051C1U, 0x0051D0U, 0x0051E2U, 0x0051E8U, 0x0051F2U, 0x005218U, 0x00523AU, 0x005248U, 0x00525AU, 0x005270U,
    0x00528AU, 0x005290U, 0x0052C9U, 0x0052E8U, 0x0052F1U, 0x0052F8U, 0x005334U, 0x005382U, 0x005391U, 0x0053AAU, 0x0053B0U, 0x00540AU,
    0x005420U, 0x005429U, 0x005470U, 0x005479U, 0x005490U, 0x005499U, 0x005548U, 0x005551U, 0x005588U, 0x005591U, 0x0055A0U, 0x0055A9U,
    0x0055D0U, 0x0055E2U, 0x0055E9U, 0x0055F2U, 0x005630U, 0x00563AU, 0x005650U, 0x00565AU, 0x005670U, 0x005681U, 0x005688U, 0x005701U,
    0x005712U, 0x005720U, 0x005734U, 0x005780U, 0x0057C9U, 0x0057D2U, 0x005800U, 0x00580AU, 0x005820U, 0x005829U, 0x005868U, 0x005879U,
    0x005888U, 0x005899U, 0x005948U, 0x005951U, 0x005988U, 0x005991U, 0x0059A0U, 0x0059A9U, 0x0059D0U, 0x0059E2U, 0x0059E9U, 0x0059F2U,
    0x005A28U, 0x005A3AU, 0x005A48U, 0x005A5AU, 0x005A70U, 0x005AAAU, 0x005AC0U, 0x005AE1U, 0x005AF0U, 0x005AF9U, 0x005B12U, 0x005B20U,
    0x005B34U, 0x005B80U, 0x005B89U, 0x005B94U, 0x005BC0U, 0x005C12U, 0x005C19U, 0x005C20U, 0x005C29U, 0x005C58U, 0x005C71U, 0x005C88U,
    0x005C91U, 0x005CB0U, 0x005CC9U, 0x005CD8U, 0x005CE1U, 0x005CE8U, 0x005CF1U, 0x005D00U, 0x005D19U, 0x005D28U, 0x005D41U, 0x005D58U,
    0x005D71U, 0x005DD0U, 0x005DF2U, 0x005E18U, 0x005E32U, 0x005E48U, 0x005E52U, 0x005E70U, 0x005E81U, 0x005E88U, 0x005EBAU, 0x005EC0U,
    0x005F34U, 0x005F98U, 0x006002U, 0x006029U, 0x006068U, 0x006071U, 0x006088U, 0x006091U, 0x006148U, 0x006151U, 0x0061D0U, 0x0061E2U,
    0x0061E9U, 0x0061F2U, 0x006228U, 0x006232U, 0x006248U, 0x006252U, 0x006270U, 0x0062AAU, 0x0062B8U, 0x0062C1U, 0x0062D8U, 0x0062E9U,
    0x0062F0U, 0x006301U, 0x006312U, 0x006320U, 0x006334U, 0x006380U, 0x0063C4U, 0x0063F8U, 0x006401U, 0x00640AU, 0x006420U, 0x006429U,
    0x006468U, 0x006471U, 0x006488U, 0x006491U, 0x006548U, 0x006551U, 0x0065A0U, 0x0065A9U, 0x0065D0U, 0x0065E2U, 0x0065E9U, 0x0065F2U,
    0x006628U, 0x006632U, 0x006648U, 0x006652U, 0x006670U, 0x0066AAU, 0x0066B8U, 0x0066E9U, 0x0066F8U, 0x006701U, 0x006712U, 0x006720U,
    0x006734U, 0x006780U, 0x006789U, 0x00679AU, 0x0067A0U, 0x006802U, 0x006821U, 0x006868U, 0x006871U, 0x006888U, 0x006891U, 0x0069DAU,
    0x0069E9U, 0x0069F2U, 0x006A28U, 0x006A32U, 0x006A48U, 0x006A52U, 0x006A71U, 0x006A78U, 0x006AA1U, 0x006ABAU, 0x006AC4U, 0x006AF9U,
    0x006B12U, 0x006B20U, 0x006B34U, 0x006BC8U, 0x006BD1U, 0x006C00U, 0x006C0AU, 0x006C20U, 0x006C29U, 0x006CB8U, 0x006CD1U, 0x006D90U,
    0x006D99U, 0x006DE0U, 0x006DE9U, 0x006DF0U, 0x006E01U, 0x006E38U, 0x006E52U, 0x006E58U, 0x006E7AU, 0x006EA8U, 0x006EB2U, 0x006EB8U,
    0x006EC2U, 0x006F00U, 0x006F34U, 0x006F80U, 0x006F92U, 0x006FA0U, 0x007009U, 0x00718AU, 0x007191U, 0x0071A2U, 0x0071D8U, 0x007201U,
    0x00723AU, 0x007278U, 0x007284U, 0x0072D0U, 0x007409U, 0x007418U, 0x007421U, 0x007428U, 0x007431U, 0x007458U, 0x007461U, 0x007520U,
    0x007529U, 0x007530U, 0x007539U, 0x00758AU, 0x007591U, 0x0075A2U, 0x0075E9U, 0x0075F0U, 0x007601U, 0x007628U, 0x007631U, 0x007638U,
    0x007642U, 0x007678U, 0x007684U, 0x0076D0U, 0x0076E1U, 0x007700U, 0x007801U, 0x007808U, 0x0078C2U, 0x0078D0U, 0x007904U, 0x0079A0U,
    0x0079AAU, 0x0079B0U, 0x0079BAU, 0x0079C0U, 0x0079CAU, 0x0079D0U, 0x0079F2U, 0x007A01U, 0x007A40U, 0x007A49U, 0x007B68U, 0x007B8AU,
    0x007C28U, 0x007C32U, 0x007C41U, 0x007C6AU, 0x007CC0U, 0x007CCAU, 0x007DE8U, 0x007E32U, 0x007E38U, 0x008001U, 0x00815AU, 0x0081F9U,
    0x008204U, 0x008250U, 0x008281U, 0x0082B2U, 0x0082D1U, 0x0082F2U, 0x008309U, 0x008312U, 0x008329U, 0x00833AU, 0x008371U, 0x00838AU,
    0x0083A9U, 0x008412U, 0x008471U, 0x00847AU, 0x008484U, 0x0084D2U, 0x0084F0U, 0x008501U, 0x008630U, 0x008639U, 0x008640U, 0x008669U,
    0x008670U, 0x008681U, 0x0087D8U, 0x0087E1U, 0x009248U, 0x009251U, 0x009270U, 0x009281U, 0x0092B8U, 0x0092C1U, 0x0092C8U, 0x0092D1U,
    0x0092F0U, 0x009301U, 0x009448U, 0x009451U, 0x009470U, 0x009481U, 0x009588U, 0x009591U, 0x0095B0U, 0x0095C1U, 0x0095F8U, 0x009601U,
    0x009608U, 0x009611U, 0x009630U, 0x009641U, 0x0096B8U, 0x0096C1U, 0x009888U, 0x009891U, 0x0098B0U, 0x0098C1U, 0x009AD8U, 0x009AEAU,
    0x009B00U, 0x009B4CU, 0x009BE8U, 0x009C01U, 0x009C80U, 0x009D01U, 0x009FB0U, 0x009FC1U, 0x009FF0U, 0x00A009U, 0x00B368U, 0x00B379U,
    0x00B400U, 0x00B409U, 0x00B4D8U, 0x00B501U, 0x00B758U, 0x00B774U, 0x00B789U, 0x00B7C8U, 0x00B801U, 0x00B892U, 0x00B8B0U, 0x00B8F9U,
    0x00B992U, 0x00B9A8U, 0x00BA01U, 0x00BA92U, 0x00BAA0U, 0x00BB01U, 0x00BB68U, 0x00BB71U, 0x00BB88U, 0x00BB92U, 0x00BBA0U, 0x00BC01U,
    0x00BDA2U, 0x00BEA0U, 0x00BEB9U, 0x00BEC0U, 0x00BEE1U, 0x00BEEAU, 0x00BEF0U, 0x00BF04U, 0x00BF50U, 0x00BF84U, 0x00BFD0U, 0x00C05AU,
    0x00C070U, 0x00C07AU, 0x00C084U, 0x00C0D0U, 0x00C101U, 0x00C3C8U, 0x00C401U, 0x00C42AU, 0x00C439U, 0x00C54AU, 0x00C551U, 0x00C558U,
    0x00C581U, 0x00C7B0U, 0x00C801U, 0x00C8F8U, 0x00C902U, 0x00C960U, 0x00C982U, 0x00C9E0U, 0x00CA34U, 0x00CA81U, 0x00CB70U, 0x00CB81U,
    0x00CBA8U, 0x00CC01U, 0x00CD60U, 0x00CD81U, 0x00CE50U, 0x00CE84U, 0x00CED8U, 0x00D001U, 0x00D0BAU, 0x00D0E0U, 0x00D101U, 0x00D2AAU,
    0x00D2F8U, 0x00D302U, 0x00D3E8U, 0x00D3FAU, 0x00D404U, 0x00D450U, 0x00D484U, 0x00D4D0U, 0x00D539U, 0x00D540U, 0x00D582U, 0x00D678U,
    0x00D802U, 0x00D829U, 0x00D9A2U, 0x00DA29U, 0x00DA68U, 0x00DA84U, 0x00DAD0U, 0x00DB5AU, 0x00DBA0U, 0x00DC02U, 0x00DC19U, 0x00DD0AU,
    0x00DD71U, 0x00DD84U, 0x00DDD1U, 0x00DF32U, 0x00DFA0U, 0x00E001U, 0x00E122U, 0x00E1C0U, 0x00E204U, 0x00E250U, 0x00E269U, 0x00E284U,
    0x00E2D1U, 0x00E3F0U, 0x00E401U, 0x00E448U, 0x00E481U, 0x00E5D8U, 0x00E5E9U, 0x00E600U, 0x00E682U, 0x00E698U, 0x00E6A2U, 0x00E749U,
    0x00E76AU, 0x00E771U, 0x00E7A2U, 0x00E7A9U, 0x00E7BAU, 0x00E7D1U, 0x00E7D8U, 0x00E801U, 0x00EE02U, 0x00F001U, 0x00F8B0U, 0x00F8C1U,
    0x00F8F0U, 0x00F901U, 0x00FA30U, 0x00FA41U, 0x00FA70U, 0x00FA81U, 0x00FAC0U, 0x00FAC9U, 0x00FAD0U, 0x00FAD9U, 0x00FAE0U, 0x00FAE9U,
    0x00FAF0U, 0x00FAF9U, 0x00FBF0U, 0x00FC01U, 0x00FDA8U, 0x00FDB1U, 0x00FDE8U, 0x00FDF1U, 0x00FDF8U, 0x00FE11U, 0x00FE28U, 0x00FE31U,
    0x00FE68U, 0x00FE81U, 0x00FEA0U, 0x00FEB1U, 0x00FEE0U, 0x00FF01U, 0x00FF68U, 0x00FF91U, 0x00FFA8U, 0x00FFB1U, 0x00FFE8U, 0x010384U,
    0x010389U, 0x010390U, 0x0103A4U, 0x0103D0U, 0x0103F9U, 0x010404U, 0x010450U, 0x010481U, 0x0104E8U, 0x010682U, 0x010788U, 0x010811U,
    0x010818U, 0x010839U, 0x010840U, 0x010851U, 0x0108A0U, 0x0108A9U, 0x0108B0U, 0x0108C9U, 0x0108F0U, 0x010921U, 0x010928U, 0x010931U,
    0x010938U, 0x010941U, 0x010948U, 0x010951U, 0x010970U, 0x010979U, 0x0109D0U, 0x0109E1U, 0x010A00U, 0x010A29U, 0x010A50U, 0x010A71U,
    0x010A78U, 0x010A84U, 0x010C19U, 0x010C2CU, 0x010C50U, 0x012304U, 0x0124E0U, 0x012754U, 0x012800U, 0x013BB4U, 0x013CA0U, 0x016001U,
    0x016728U, 0x016759U, 0x01677AU, 0x016791U, 0x0167A0U, 0x0167ECU, 0x0167F0U, 0x016801U, 0x016930U, 0x016939U, 0x016940U, 0x016969U,
    0x016970U, 0x016981U, 0x016B40U, 0x016B79U, 0x016B80U, 0x016BFAU, 0x016C01U, 0x016CB8U, 0x016D01U, 0x016D38U, 0x016D41U, 0x016D78U,
    0x016D81U, 0x016DB8U, 0x016DC1U, 0x016DF8U, 0x016E01U, 0x016E38U, 0x016E41U, 0x016E78U, 0x016E81U, 0x016EB8U, 0x016EC1U, 0x016EF8U,
    0x016F02U, 0x017000U, 0x017179U, 0x017180U, 0x018029U, 0x01803CU, 0x018040U, 0x01810CU, 0x018152U, 0x018180U, 0x018189U, 0x0181B0U,
    0x0181C4U, 0x0181D9U, 0x0181E8U, 0x018209U, 0x0184B8U, 0x0184CAU, 0x0184D8U, 0x0184E9U, 0x018500U, 0x018509U, 0x0187D8U, 0x0187E1U,
    0x018800U, 0x018829U, 0x018980U, 0x018989U, 0x018C78U, 0x018C94U, 0x018CB0U, 0x018D01U, 0x018E00U, 0x018F81U, 0x019000U, 0x019104U,
    0x019150U, 0x019244U, 0x019280U, 0x01928CU, 0x019300U, 0x019404U, 0x019450U, 0x01958CU, 0x019600U, 0x01A001U, 0x026E00U, 0x027001U,
    0x052468U, 0x052681U, 0x0527F0U, 0x052801U, 0x053068U, 0x053081U, 0x053104U, 0x053151U, 0x053160U, 0x053201U, 0x05337AU, 0x053398U,
    0x0533A2U, 0x0533F0U, 0x0533F9U, 0x0534F2U, 0x053501U, 0x053734U, 0x053782U, 0x053790U, 0x0538B9U, 0x053900U, 0x053911U, 0x053C48U,
    0x053C59U, 0x053E58U, 0x053E81U, 0x053E90U, 0x053E99U, 0x053EA0U, 0x053EA9U, 0x053ED0U, 0x053F91U, 0x054012U, 0x054019U, 0x054032U,
    0x054039U, 0x05405AU, 0x054061U, 0x05411AU, 0x054140U, 0x054162U, 0x054168U, 0x054184U, 0x0541B0U, 0x054201U, 0x0543A0U, 0x054402U,
    0x054411U, 0x0545A2U, 0x054630U, 0x054684U, 0x0546D0U, 0x054702U, 0x054791U, 0x0547C0U, 0x0547D9U, 0x0547E0U, 0x0547E9U, 0x0547FAU,
    0x054804U, 0x054851U, 0x054932U, 0x054970U, 0x054981U, 0x054A3AU, 0x054AA0U, 0x054B01U, 0x054BE8U, 0x054C02U, 0x054C21U, 0x054D9AU,
    0x054E08U, 0x054E79U, 0x054E84U, 0x054ED0U, 0x054F01U, 0x054F2AU, 0x054F31U, 0x054F84U, 0x054FD1U, 0x054FF8U, 0x055001U, 0x05514AU,
    0x0551B8U, 0x055201U, 0x05521AU, 0x055221U, 0x055262U, 0x055270U, 0x055284U, 0x0552D0U, 0x055301U, 0x0553B8U, 0x0553D1U, 0x0553DAU,
    0x0553F1U, 0x055582U, 0x055589U, 0x055592U, 0x0555A9U, 0x0555BAU, 0x0555C9U, 0x0555F2U, 0x055601U, 0x05560AU, 0x055611U, 0x055618U,
    0x0556D9U, 0x0556F0U, 0x055701U, 0x05575AU, 0x055780U, 0x055791U, 0x0557AAU, 0x0557B8U, 0x055809U, 0x055838U, 0x055849U, 0x055878U,
    0x055889U, 0x0558B8U, 0x055901U, 0x055938U, 0x055941U, 0x055978U, 0x055981U, 0x055AD8U, 0x055AE1U, 0x055B50U, 0x055B81U, 0x055F1AU,
    0x055F58U, 0x055F62U, 0x055F70U, 0x055F84U, 0x055FD0U, 0x056001U, 0x06BD20U, 0x06BD81U, 0x06BE38U, 0x06BE59U, 0x06BFE0U, 0x07C801U,
    0x07D370U, 0x07D381U, 0x07D6D0U, 0x07D801U, 0x07D838U, 0x07D899U, 0x07D8C0U, 0x07D8E9U, 0x07D8F2U, 0x07D8F9U, 0x07D948U, 0x07D951U,
    0x07D9B8U, 0x07D9C1U, 0x07D9E8U, 0x07D9F1U, 0x07D9F8U, 0x07DA01U, 0x07DA10U, 0x07DA19U, 0x07DA28U, 0x07DA31U, 0x07DD90U, 0x07DE99U,
    0x07E9F0U, 0x07EA81U, 0x07EC80U, 0x07EC91U, 0x07EE40U, 0x07EF81U, 0x07EFE0U, 0x07F002U, 0x07F080U, 0x07F102U, 0x07F180U, 0x07F381U,
    0x07F3A8U, 0x07F3B1U, 0x07F7E8U, 0x07F884U, 0x07F8D0U, 0x07F909U, 0x07F9D8U, 0x07FA09U, 0x07FAD8U, 0x07FB31U, 0x07FDF8U, 0x07FE11U,
    0x07FE40U, 0x07FE51U, 0x07FE80U, 0x07FE91U, 0x07FEC0U, 0x07FED1U, 0x07FEE8U, 0x080001U, 0x080060U, 0x080069U, 0x080138U, 0x080141U,
    0x0801D8U, 0x0801E1U, 0x0801F0U, 0x0801F9U, 0x080270U, 0x080281U, 0x0802F0U, 0x080401U, 0x0807D8U, 0x08083CU, 0x0809A0U, 0x080A04U,
    0x080BC8U, 0x080C54U, 0x080C60U, 0x080FEAU, 0x080FF0U, 0x081401U, 0x0814E8U, 0x081501U, 0x081688U, 0x081702U, 0x08170CU, 0x0817E0U,
    0x081801U, 0x081904U, 0x081920U, 0x081969U, 0x081A0CU, 0x081A11U, 0x081A54U, 0x081A58U, 0x081A81U, 0x081BB2U, 0x081BD8U, 0x081C01U,
    0x081CF0U, 0x081D01U, 0x081E20U, 0x081E41U, 0x081E80U, 0x081E8CU, 0x081EB0U, 0x082001U, 0x0824F0U, 0x082504U, 0x082550U, 0x082581U,
    0x0826A0U, 0x0826C1U, 0x0827E0U, 0x082801U, 0x082940U, 0x082981U, 0x082B20U, 0x082B81U, 0x082BD8U, 0x082BE1U, 0x082C58U, 0x082C61U,
    0x082C98U, 0x082CA1U, 0x082CB0U, 0x082CB9U, 0x082D10U, 0x082D19U, 0x082D90U, 0x082D99U, 0x082DD0U, 0x082DD9U, 0x082DE8U, 0x083001U,
    0x0839B8U, 0x083A01U, 0x083AB0U, 0x083B01U, 0x083B40U, 0x083C01U, 0x083C30U, 0x083C39U, 0x083D88U, 0x083D91U, 0x083DD8U, 0x084001U,
    0x084030U, 0x084041U, 0x084048U, 0x084051U, 0x0841B0U, 0x0841B9U, 0x0841C8U, 0x0841E1U, 0x0841E8U, 0x0841F9U, 0x0842B0U, 0x0842C4U,
    0x084301U, 0x0843B8U, 0x0843CCU, 0x084401U, 0x0844F8U, 0x08453CU, 0x084580U, 0x084701U, 0x084798U, 0x0847A1U, 0x0847B0U, 0x0847DCU,
    0x084801U, 0x0848B4U, 0x0848E0U, 0x084901U, 0x0849D0U, 0x084C01U, 0x084DC0U, 0x084DE4U, 0x084DF1U, 0x084E04U, 0x084E80U, 0x084E94U,
    0x085001U, 0x08500AU, 0x085020U, 0x08502AU, 0x085038U, 0x085062U, 0x085081U, 0x0850A0U, 0x0850A9U, 0x0850C0U, 0x0850C9U, 0x0851B0U,
    0x0851C2U, 0x0851D8U, 0x0851FAU, 0x085204U, 0x085248U, 0x085301U, 0x0853ECU, 0x0853F8U, 0x085401U, 0x0854ECU, 0x085500U, 0x085601U,
    0x085640U, 0x085649U, 0x08572AU, 0x085738U, 0x08575CU, 0x085780U, 0x085801U, 0x0859B0U, 0x085A01U, 0x085AB0U, 0x085AC4U, 0x085B01U,
    0x085B98U, 0x085BC4U, 0x085C01U, 0x085C90U, 0x085D4CU, 0x085D80U, 0x086001U, 0x086248U, 0x086401U, 0x086598U, 0x086601U, 0x086798U,
    0x0867D4U, 0x086801U, 0x086922U, 0x086940U, 0x086984U, 0x0869D0U, 0x087304U, 0x0873F8U, 0x087401U, 0x087550U, 0x08755AU, 0x087568U,
    0x087581U, 0x087590U, 0x0877EAU, 0x087801U, 0x0878ECU, 0x087939U, 0x087940U, 0x087981U, 0x087A32U, 0x087A8CU, 0x087AA8U, 0x087B81U,
    0x087C12U, 0x087C30U, 0x087D81U, 0x087E2CU, 0x087E60U, 0x087F01U, 0x087FB8U, 0x088002U, 0x088019U, 0x0881C2U, 0x088238U, 0x088294U,
    0x088382U, 0x088389U, 0x08839AU, 0x0883A9U, 0x0883B0U, 0x0883FAU, 0x088419U, 0x088582U, 0x0885D8U, 0x088612U, 0x088618U, 0x088681U,
    0x088748U, 0x088784U, 0x0887D0U, 0x088802U, 0x088819U, 0x08893AU, 0x0889A8U, 0x0889B4U, 0x088A00U, 0x088A21U, 0x088A2AU, 0x088A39U,
    0x088A40U, 0x088A81U, 0x088B9AU, 0x088BA0U, 0x088BB1U, 0x088BB8U, 0x088C02U, 0x088C19U, 0x088D9AU, 0x088E09U, 0x088E28U, 0x088E4AU,
    0x088E68U, 0x088E72U, 0x088E84U, 0x088ED1U, 0x088ED8U, 0x088EE1U, 0x088EE8U, 0x088F0CU, 0x088FA8U, 0x089001U, 0x089090U, 0x089099U,
    0x089162U, 0x0891C0U, 0x0891F2U, 0x0891F9U, 0x08920AU, 0x089210U, 0x089401U, 0x089438U, 0x089441U, 0x089448U, 0x089451U, 0x089470U,
    0x089479U, 0x0894F0U, 0x0894F9U, 0x089548U, 0x089581U, 0x0896FAU, 0x089758U, 0x089784U, 0x0897D0U, 0x089802U, 0x089820U, 0x089829U,
    0x089868U, 0x089879U, 0x089888U, 0x089899U, 0x089948U, 0x089951U, 0x089988U, 0x089991U, 0x0899A0U, 0x0899A9U, 0x0899D0U, 0x0899DAU,
    0x0899E9U, 0x0899F2U, 0x089A28U, 0x089A3AU, 0x089A48U, 0x089A5AU, 0x089A70U, 0x089A81U, 0x089A88U, 0x089ABAU, 0x089AC0U, 0x089AE9U,
    0x089B12U, 0x089B20U, 0x089B32U, 0x089B68U, 0x089B82U, 0x089BA8U, 0x08A001U, 0x08A1AAU, 0x08A239U, 0x08A258U, 0x08A284U, 0x08A2D0U,
    0x08A2F2U, 0x08A2F9U, 0x08A310U, 0x08A401U, 0x08A582U, 0x08A621U, 0x08A630U, 0x08A639U, 0x08A640U, 0x08A684U, 0x08A6D0U, 0x08AC01U,
    0x08AD7AU, 0x08ADB0U, 0x08ADC2U, 0x08AE08U, 0x08AEC1U, 0x08AEE2U, 0x08AEF0U, 0x08B001U, 0x08B182U, 0x08B208U, 0x08B221U, 0x08B228U,
    0x08B284U, 0x08B2D0U, 0x08B401U, 0x08B55AU, 0x08B5C1U, 0x08B5C8U, 0x08B604U, 0x08B650U, 0x08B801U, 0x08B8D8U, 0x08B8EAU, 0x08B960U,
    0x08B984U, 0x08B9E0U, 0x08BA01U, 0x08BA38U, 0x08C001U, 0x08C162U, 0x08C1D8U, 0x08C501U, 0x08C704U, 0x08C798U, 0x08C7F9U, 0x08C838U,
    0x08C849U, 0x08C850U, 0x08C861U, 0x08C8A0U, 0x08C8A9U, 0x08C8B8U, 0x08C8C1U, 0x08C982U, 0x08C9B0U, 0x08C9BAU, 0x08C9C8U, 0x08C9DAU,
    0x08C9F9U, 0x08CA02U, 0x08CA09U, 0x08CA12U, 0x08CA20U, 0x08CA84U, 0x08CAD0U, 0x08CD01U, 0x08CD40U, 0x08CD51U, 0x08CE8AU, 0x08CEC0U,
    0x08CED2U, 0x08CF09U, 0x08CF10U, 0x08CF19U, 0x08CF22U, 0x08CF28U, 0x08D001U, 0x08D00AU, 0x08D059U, 0x08D19AU, 0x08D1D1U, 0x08D1DAU,
    0x08D1F8U, 0x08D23AU, 0x08D240U, 0x08D281U, 0x08D28AU, 0x08D2E1U, 0x08D452U, 0x08D4D0U, 0x08D4E9U, 0x08D4F0U, 0x08D581U, 0x08D7C8U,
    0x08E001U, 0x08E048U, 0x08E051U, 0x08E17AU, 0x08E1B8U, 0x08E1C2U, 0x08E201U, 0x08E208U, 0x08E284U, 0x08E368U, 0x08E391U, 0x08E480U,
    0x08E492U, 0x08E540U, 0x08E54AU, 0x08E5B8U, 0x08E801U, 0x08E838U, 0x08E841U, 0x08E850U, 0x08E859U, 0x08E98AU, 0x08E9B8U, 0x08E9D2U,
    0x08E9D8U, 0x08E9E2U, 0x08E9F0U, 0x08E9FAU, 0x08EA31U, 0x08EA3AU, 0x08EA40U, 0x08EA84U, 0x08EAD0U, 0x08EB01U, 0x08EB30U, 0x08EB39U,
    0x08EB48U, 0x08EB51U, 0x08EC52U, 0x08EC78U, 0x08EC82U, 0x08EC90U, 0x08EC9AU, 0x08ECC1U, 0x08ECC8U, 0x08ED04U, 0x08ED50U, 0x08F701U,
    0x08F79AU, 0x08F7B8U, 0x08F802U, 0x08F811U, 0x08F81AU, 0x08F821U, 0x08F888U, 0x08F891U, 0x08F9A2U, 0x08F9D8U, 0x08F9F2U, 0x08FA18U,
    0x08FA84U, 0x08FAD0U, 0x08FD81U, 0x08FD88U, 0x08FE04U, 0x08FEA8U, 0x090001U, 0x091CD0U, 0x092004U, 0x092378U, 0x092401U, 0x092A20U,
    0x097C81U, 0x097F88U, 0x098001U, 0x09A180U, 0x09A202U, 0x09A209U, 0x09A23AU, 0x09A2B0U, 0x0A2001U, 0x0A3238U, 0x0B4001U, 0x0B51C8U,
    0x0B5201U, 0x0B52F8U, 0x0B5304U, 0x0B5350U, 0x0B5381U, 0x0B55F8U, 0x0B5604U, 0x0B5650U, 0x0B5681U, 0x0B5770U, 0x0B5782U, 0x0B57A8U,
    0x0B5801U, 0x0B5982U, 0x0B59B8U, 0x0B5A01U, 0x0B5A20U, 0x0B5A84U, 0x0B5AD0U, 0x0B5ADCU, 0x0B5B10U, 0x0B5B19U, 0x0B5BC0U, 0x0B5BE9U,
    0x0B5C80U, 0x0B7201U, 0x0B7404U, 0x0B74B8U, 0x0B7801U, 0x0B7A58U, 0x0B7A7AU, 0x0B7A81U, 0x0B7A8AU, 0x0B7C40U, 0x0B7C7AU, 0x0B7C99U,
    0x0B7D00U, 0x0B7F01U, 0x0B7F10U, 0x0B7F19U, 0x0B7F22U, 0x0B7F28U, 0x0B7F82U, 0x0B7F90U, 0x0B8001U, 0x0C3FC0U, 0x0C4001U, 0x0C66B0U,
    0x0C6801U, 0x0C6848U, 0x0D7F81U, 0x0D7FA0U, 0x0D7FA9U, 0x0D7FE0U, 0x0D7FE9U, 0x0D7FF8U, 0x0D8001U, 0x0D8918U, 0x0D8991U, 0x0D8998U,
    0x0D8A81U, 0x0D8A98U, 0x0D8AA9U, 0x0D8AB0U, 0x0D8B21U, 0x0D8B40U, 0x0D8B81U, 0x0D97E0U, 0x0DE001U, 0x0DE358U, 0x0DE381U, 0x0DE3E8U,
    0x0DE401U, 0x0DE448U, 0x0DE481U, 0x0DE4D0U, 0x0DE4EAU, 0x0DE4F8U, 0x0E7802U, 0x0E7970U, 0x0E7982U, 0x0E7A38U, 0x0E8B2AU, 0x0E8B50U,
    0x0E8B6AU, 0x0E8B98U, 0x0E8BDAU, 0x0E8C18U, 0x0E8C2AU, 0x0E8C60U, 0x0E8D52U, 0x0E8D70U, 0x0E9212U, 0x0E9228U, 0x0E9604U, 0x0E96A0U,
    0x0E9704U, 0x0E97A0U, 0x0E9B04U, 0x0E9BC8U, 0x0EA001U, 0x0EA2A8U, 0x0EA2B1U, 0x0EA4E8U, 0x0EA4F1U, 0x0EA500U, 0x0EA511U, 0x0EA518U,
    0x0EA529U, 0x0EA538U, 0x0EA549U, 0x0EA568U, 0x0EA571U, 0x0EA5D0U, 0x0EA5D9U, 0x0EA5E0U, 0x0EA5E9U, 0x0EA620U, 0x0EA629U, 0x0EA830U,
    0x0EA839U, 0x0EA858U, 0x0EA869U, 0x0EA8A8U, 0x0EA8B1U, 0x0EA8E8U, 0x0EA8F1U, 0x0EA9D0U, 0x0EA9D9U, 0x0EA9F8U, 0x0EAA01U, 0x0EAA28U,
    0x0EAA31U, 0x0EAA38U, 0x0EAA51U, 0x0EAA88U, 0x0EAA91U, 0x0EB530U, 0x0EB541U, 0x0EB608U, 0x0EB611U, 0x0EB6D8U, 0x0EB6E1U, 0x0EB7D8U,
    0x0EB7E1U, 0x0EB8A8U, 0x0EB8B1U, 0x0EB9A8U, 0x0EB9B1U, 0x0EBA78U, 0x0EBA81U, 0x0EBB78U, 0x0EBB81U, 0x0EBC48U, 0x0EBC51U, 0x0EBD48U,
    0x0EBD51U, 0x0EBE18U, 0x0EBE21U, 0x0EBE60U, 0x0EBE74U, 0x0EC000U, 0x0ED002U, 0x0ED1B8U, 0x0ED1DAU, 0x0ED368U, 0x0ED3AAU, 0x0ED3B0U,
    0x0ED422U, 0x0ED428U, 0x0ED4DAU, 0x0ED500U, 0x0ED50AU, 0x0ED580U, 0x0EF801U, 0x0EF8F8U, 0x0EF929U, 0x0EF958U, 0x0F0002U, 0x0F0038U,
    0x0F0042U, 0x0F00C8U, 0x0F00DAU, 0x0F0110U, 0x0F011AU, 0x0F0128U, 0x0F0132U, 0x0F0158U, 0x0F0181U, 0x0F0370U, 0x0F047AU, 0x0F0480U,
    0x0F0801U, 0x0F0968U, 0x0F0982U, 0x0F09B9U, 0x0F09F0U, 0x0F0A04U, 0x0F0A50U, 0x0F0A71U, 0x0F0A78U, 0x0F1481U, 0x0F1572U, 0x0F1578U,
    0x0F1601U, 0x0F1762U, 0x0F1784U, 0x0F17D0U, 0x0F2681U, 0x0F2762U, 0x0F2784U, 0x0F27D0U, 0x0F3F01U, 0x0F3F38U, 0x0F3F41U, 0x0F3F60U,
    0x0F3F69U, 0x0F3F78U, 0x0F3F81U, 0x0F3FF8U, 0x0F4001U, 0x0F4628U, 0x0F463CU, 0x0F4682U, 0x0F46B8U, 0x0F4801U, 0x0F4A22U, 0x0F4A59U,
    0x0F4A60U, 0x0F4A84U, 0x0F4AD0U, 0x0F638CU, 0x0F6560U, 0x0F656CU, 0x0F6580U, 0x0F658CU, 0x0F65A8U, 0x0F680CU, 0x0F6970U, 0x0F697CU,
    0x0F69F0U, 0x0F7001U, 0x0F7020U, 0x0F7029U, 0x0F7100U, 0x0F7109U, 0x0F7118U, 0x0F7121U, 0x0F7128U, 0x0F7139U, 0x0F7140U, 0x0F7149U,
    0x0F7198U, 0x0F71A1U, 0x0F71C0U, 0x0F71C9U, 0x0F71D0U, 0x0F71D9U, 0x0F71E0U, 0x0F7211U, 0x0F7218U, 0x0F7239U, 0x0F7240U, 0x0F7249U,
    0x0F7250U, 0x0F7259U, 0x0F7260U, 0x0F7269U, 0x0F7280U, 0x0F7289U, 0x0F7298U, 0x0F72A1U, 0x0F72A8U, 0x0F72B9U, 0x0F72C0U, 0x0F72C9U,
    0x0F72D0U, 0x0F72D9U, 0x0F72E0U, 0x0F72E9U, 0x0F72F0U, 0x0F72F9U, 0x0F7300U, 0x0F7309U, 0x0F7318U, 0x0F7321U, 0x0F7328U, 0x0F7339U,
    0x0F7358U, 0x0F7361U, 0x0F7398U, 0x0F73A1U, 0x0F73C0U, 0x0F73C9U, 0x0F73E8U, 0x0F73F1U, 0x0F73F8U, 0x0F7401U, 0x0F7450U, 0x0F7459U,
    0x0F74E0U, 0x0F7509U, 0x0F7520U, 0x0F7529U, 0x0F7550U, 0x0F7559U, 0x0F75E0U, 0x0F8804U, 0x0F8868U, 0x0FDF84U, 0x0FDFD0U, 0x100001U,
    0x153700U, 0x153801U, 0x15B9D0U, 0x15BA01U, 0x15C0F0U, 0x15C101U, 0x167510U, 0x167581U, 0x175F08U, 0x175F81U, 0x1772F0U, 0x17C001U,
    0x17D0F0U, 0x180001U, 0x189A58U, 0x189A81U, 0x191D80U, 0x700802U, 0x700F80U,
};

constexpr bool is_unicode_whitespace(uint32_t cp) noexcept {
    if (cp <= 0x20U) {
        return cp == 0x20U || (cp >= 0x09U && cp <= 0x0DU);
    }
    if (cp <= 0xA0U) {
        return cp == 0x85U || cp == 0xA0U;
    }
    if (cp >= 0x2000U && cp <= 0x200AU) {
        return true;
    }
    return cp == 0x1680U || cp == 0x2028U || cp == 0x2029U ||
           cp == 0x202FU || cp == 0x205FU || cp == 0x3000U;
}

constexpr std::array<uint8_t, 128> make_ascii_cat_table() noexcept {
    std::array<uint8_t, 128> t{};
    for (uint32_t c = 0; c < 128U; ++c) {
        uint8_t fl = kCatValid;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            fl |= kCatLetter;
        } else if (c >= '0' && c <= '9') {
            fl |= kCatNumber;
        } else if (c == 0x20U || (c >= 0x09U && c <= 0x0DU)) {
            fl |= kCatWhitespace;
        }
        t[c] = fl;
    }
    return t;
}

inline constexpr auto kAsciiCatTable = make_ascii_cat_table();

inline uint8_t codepoint_cat_flags(uint32_t cp) noexcept {
    if (cp < 0x80U) {
        return kAsciiCatTable[cp];
    }
    if (cp > 0x10FFFFU) {
        return 0U;  // OUT_OF_RANGE
    }
    const uint32_t key = (cp << 3U) | 0x07U;
    const auto it = std::upper_bound(kUnicodeLmnRanges.begin(), kUnicodeLmnRanges.end(), key);
    uint8_t fl = kCatValid;
    if (it != kUnicodeLmnRanges.begin()) {
        fl |= static_cast<uint8_t>((*(it - 1)) & 0x07U);
    }
    if (is_unicode_whitespace(cp)) {
        fl |= kCatWhitespace;
    }
    return fl;
}

constexpr uint32_t ascii_tolower_cp(uint32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') ? (cp + ('a' - 'A')) : cp;
}

bool set_err(std::string* out, std::string msg) {
    if (out != nullptr) {
        *out = std::move(msg);
    }
    return false;
}

uint64_t fnv1a_bytes(std::string_view sv, uint64_t h = 14695981039346656037ULL) noexcept {
    for (unsigned char c : sv) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t hash_merge_pair(std::string_view left, std::string_view right) noexcept {
    uint64_t h = fnv1a_bytes(left);
    h ^= 0xFFU;
    h *= 1099511628211ULL;
    h = fnv1a_bytes(right, h);
    h ^= (h >> 33U);
    return h;
}

std::string encode_cp_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80U) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800U) {
        s.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000U) {
        s.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        s.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        s.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
    return s;
}

void build_gpt2_byte_tables(std::array<std::string, 256>* byte_to_gpt2,
                            std::array<int16_t, 512>* gpt2_cp_to_byte) {
    gpt2_cp_to_byte->fill(-1);
    std::array<bool, 256> direct{};
    for (int b = 0x21; b <= 0x7E; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<std::size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<std::size_t>(b)] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = direct[static_cast<std::size_t>(b)]
                                ? static_cast<uint32_t>(b)
                                : static_cast<uint32_t>(256 + extra++);
        (*byte_to_gpt2)[static_cast<std::size_t>(b)] = encode_cp_utf8(cp);
        (*gpt2_cp_to_byte)[cp] = static_cast<int16_t>(b);
    }
}

struct DecodedCpSpan {
    uint32_t cp;
    uint32_t byte_beg;
    uint32_t byte_end;
    uint8_t flags;
};

void decode_utf8_spans(std::string_view sv, std::vector<DecodedCpSpan>* out) {
    out->clear();
    out->reserve(sv.size());
    std::size_t i = 0;
    const std::size_t n = sv.size();
    while (i < n) {
        const uint32_t beg = static_cast<uint32_t>(i);
        const uint8_t b0 = static_cast<uint8_t>(sv[i]);
        uint32_t cp = 0xFFFD;
        if (b0 < 0x80U) {
            cp = b0;
            ++i;
        } else if ((b0 & 0xE0U) == 0xC0U && i + 1 < n &&
                   (static_cast<uint8_t>(sv[i + 1]) & 0xC0U) == 0x80U) {
            const uint32_t cand =
                ((b0 & 0x1FU) << 6U) | (static_cast<uint8_t>(sv[i + 1]) & 0x3FU);
            if (cand >= 0x80U) {
                cp = cand;
                i += 2;
            } else {
                ++i;
            }
        } else if ((b0 & 0xF0U) == 0xE0U && i + 2 < n &&
                   (static_cast<uint8_t>(sv[i + 1]) & 0xC0U) == 0x80U &&
                   (static_cast<uint8_t>(sv[i + 2]) & 0xC0U) == 0x80U) {
            const uint32_t cand = ((b0 & 0x0FU) << 12U) |
                                  ((static_cast<uint8_t>(sv[i + 1]) & 0x3FU) << 6U) |
                                  (static_cast<uint8_t>(sv[i + 2]) & 0x3FU);
            if (cand >= 0x800U) {
                cp = cand;
                i += 3;
            } else {
                ++i;
            }
        } else if ((b0 & 0xF8U) == 0xF0U && i + 3 < n &&
                   (static_cast<uint8_t>(sv[i + 1]) & 0xC0U) == 0x80U &&
                   (static_cast<uint8_t>(sv[i + 2]) & 0xC0U) == 0x80U &&
                   (static_cast<uint8_t>(sv[i + 3]) & 0xC0U) == 0x80U) {
            const uint32_t cand = ((b0 & 0x07U) << 18U) |
                                  ((static_cast<uint8_t>(sv[i + 1]) & 0x3FU) << 12U) |
                                  ((static_cast<uint8_t>(sv[i + 2]) & 0x3FU) << 6U) |
                                  (static_cast<uint8_t>(sv[i + 3]) & 0x3FU);
            if (cand >= 0x10000U && cand <= 0x10FFFFU) {
                cp = cand;
                i += 4;
            } else {
                ++i;
            }
        } else {
            ++i;
        }
        out->push_back(DecodedCpSpan{cp, beg, static_cast<uint32_t>(i), codepoint_cat_flags(cp)});
    }
}

std::size_t utf8_char_len_from_lead(uint8_t b) noexcept {
    static constexpr uint8_t kLen[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return kLen[b >> 4U];
}

// Finds the byte prefix of `buf` consisting solely of complete UTF-8 sequences, holding
// back 1..3 trailing bytes only if they form a valid incomplete multi-byte UTF-8 prefix.
std::size_t find_complete_utf8_prefix(std::string_view buf) noexcept {
    const std::size_t n = buf.size();
    if (n == 0) {
        return 0;
    }
    // Inspect up to the last 3 bytes for a multi-byte UTF-8 lead byte
    const std::size_t max_back = std::min<std::size_t>(n, 3U);
    for (std::size_t back = 1; back <= max_back; ++back) {
        const std::size_t idx = n - back;
        const uint8_t b = static_cast<uint8_t>(buf[idx]);
        if ((b & 0xC0U) == 0x80U) {
            continue;  // Continuation byte; keep walking back toward its lead byte
        }
        if (b < 0x80U) {
            return n;  // Ends with complete ASCII or invalid orphan continuation bytes
        }
        std::size_t expected = 0;
        if ((b & 0xE0U) == 0xC0U && b >= 0xC2U) {
            expected = 2;
        } else if ((b & 0xF0U) == 0xE0U) {
            expected = 3;
        } else if ((b & 0xF8U) == 0xF0U && b <= 0xF4U) {
            expected = 4;
        } else {
            return n;  // Invalid lead byte -> flush immediately
        }
        for (std::size_t k = idx + 1; k < n; ++k) {
            if ((static_cast<uint8_t>(buf[k]) & 0xC0U) != 0x80U) {
                return n;
            }
        }
        return (back < expected) ? idx : n;
    }
    return n;
}

std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    auto is_ws = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    while (!sv.empty() && is_ws(sv.front())) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && is_ws(sv.back())) {
        sv.remove_suffix(1);
    }
    return sv;
}

}  // namespace

// ============================================================================
// 2. StreamingDetokenizer
// ============================================================================

std::string StreamingDetokenizer::push(int32_t token_id) {
    if (tok_ == nullptr) {
        return {};
    }
    const std::string_view piece = tok_->token_raw_piece(token_id, /*include_special=*/!skip_special_);
    if (piece.empty()) {
        return {};
    }
    pending_.append(piece.data(), piece.size());
    const std::size_t ready_len = find_complete_utf8_prefix(pending_);
    if (ready_len == 0) {
        return {};
    }
    std::string out = pending_.substr(0, ready_len);
    pending_.erase(0, ready_len);
    return out;
}

std::string StreamingDetokenizer::flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
}

// ============================================================================
// 3. Tokenizer Initialization & O(1) Zero-Alloc Hash Lookups
// ============================================================================

bool Tokenizer::init(const PackLoader& pack, std::string* err_out) {
    initialized_ = false;
    if (!pack.is_open()) {
        return set_err(err_out, "PackLoader is not open");
    }

    const VocabPackHeader& hdr = pack.header();
    if (hdr.vocab_size == 0 || hdr.merges_count == 0) {
        return set_err(err_out, "vocab.xcal has zero vocab_size or merges_count");
    }

    vocab_size_ = hdr.vocab_size;
    merges_count_ = hdr.merges_count;
    eos_token_id_ = static_cast<int32_t>(hdr.eos_token_id);
    ple_eos_token_id_ = static_cast<int32_t>(hdr.ple_eos_token_id);
    pad_token_id_ = static_cast<int32_t>(hdr.pad_token_id);
    add_bos_ = (hdr.flags & 2U) != 0U;
    add_eos_ = (hdr.flags & 4U) != 0U;
    ignore_merges_ = true;

    std::array<int16_t, 512> gpt2_cp_to_byte{};
    build_gpt2_byte_tables(&byte_to_gpt2_, &gpt2_cp_to_byte);
    single_byte_token_id_.fill(kTokenNull);

    // Copy token strings, types, and decoded raw pieces into flat contiguous arenas
    gpt2_tok_blob_.clear();
    gpt2_tok_blob_.reserve(static_cast<std::size_t>(hdr.token_bytes_len));
    gpt2_tok_offsets_.assign(vocab_size_ + 1U, 0U);
    token_types_.assign(vocab_size_, 0);

    raw_piece_blob_.clear();
    raw_piece_blob_.reserve(static_cast<std::size_t>(hdr.token_bytes_len));
    raw_piece_offsets_.assign(vocab_size_ + 1U, 0U);
    special_tokens_.clear();

    uint32_t ht_cap = 1U;
    while (ht_cap < vocab_size_ * 2U) {
        ht_cap <<= 1U;
    }
    tok_ht_.assign(ht_cap, TokHashEntry{});
    tok_ht_mask_ = ht_cap - 1U;

    std::vector<DecodedCpSpan> tmp_cps;
    for (uint32_t id = 0; id < vocab_size_; ++id) {
        const std::string_view sv = pack.token_bytes(id);
        const int32_t ttype = pack.token_type(id);
        token_types_[id] = ttype;

        const uint32_t g_off = static_cast<uint32_t>(gpt2_tok_blob_.size());
        gpt2_tok_offsets_[id] = g_off;
        gpt2_tok_blob_.append(sv.data(), sv.size());

        // Insert into open-addressed token->id table (keep earliest ID on collision)
        uint32_t slot = static_cast<uint32_t>(fnv1a_bytes(sv)) & tok_ht_mask_;
        while (tok_ht_[slot].token_id != kTokenNull) {
            const std::string_view exist(
                gpt2_tok_blob_.data() + tok_ht_[slot].str_off, tok_ht_[slot].str_len);
            if (exist == sv) {
                break;
            }
            slot = (slot + 1U) & tok_ht_mask_;
        }
        if (tok_ht_[slot].token_id == kTokenNull) {
            tok_ht_[slot] = TokHashEntry{
                g_off, static_cast<uint32_t>(sv.size()), static_cast<int32_t>(id)};
        }

        // Build decoded raw byte piece
        raw_piece_offsets_[id] = static_cast<uint32_t>(raw_piece_blob_.size());
        const auto tt = static_cast<TokenType>(ttype);
        if (tt == TokenType::kNormal || tt == TokenType::kByte) {
            decode_utf8_spans(sv, &tmp_cps);
            bool all_mapped = !tmp_cps.empty();
            for (const auto& sp : tmp_cps) {
                if (sp.cp >= gpt2_cp_to_byte.size() || gpt2_cp_to_byte[sp.cp] < 0) {
                    all_mapped = false;
                    break;
                }
            }
            if (all_mapped) {
                for (const auto& sp : tmp_cps) {
                    raw_piece_blob_.push_back(
                        static_cast<char>(static_cast<uint8_t>(gpt2_cp_to_byte[sp.cp])));
                }
            } else {
                raw_piece_blob_.append(sv.data(), sv.size());
            }
        } else {
            raw_piece_blob_.append(sv.data(), sv.size());
            if ((tt == TokenType::kControl || tt == TokenType::kUserDefined ||
                 tt == TokenType::kUnknown) &&
                !sv.empty()) {
                special_tokens_.push_back(
                    SpecialTokenEntry{std::string(sv), static_cast<int32_t>(id)});
            }
        }
    }
    gpt2_tok_offsets_[vocab_size_] = static_cast<uint32_t>(gpt2_tok_blob_.size());
    raw_piece_offsets_[vocab_size_] = static_cast<uint32_t>(raw_piece_blob_.size());

    for (int b = 0; b < 256; ++b) {
        single_byte_token_id_[static_cast<std::size_t>(b)] =
            lookup_gpt2_token(byte_to_gpt2_[static_cast<std::size_t>(b)]);
    }

    // Sort special tokens by descending length for greedy longest-match partitioning
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialTokenEntry& a, const SpecialTokenEntry& b) {
                  if (a.text.size() != b.text.size()) {
                      return a.text.size() > b.text.size();
                  }
                  return a.token_id < b.token_id;
              });

    // Resolve canonical Qwen4 control token IDs dynamically (falling back to spec constants)
    auto find_sp = [&](std::string_view lit, int32_t fallback) {
        const int32_t id = special_token_to_id(lit);
        return (id >= 0) ? id : fallback;
    };
    im_start_id_ = find_sp("<|im_start|>", kQwen4ImStartId);
    im_end_id_ = find_sp("<|im_end|>", kQwen4ImEndId);
    think_start_id_ = find_sp("<think>", kQwen4ThinkStartId);
    think_end_id_ = find_sp("</think>", kQwen4ThinkEndId);
    tool_call_start_id_ = find_sp("<tool_call>", kQwen4ToolCallStartId);
    tool_call_end_id_ = find_sp("</tool_call>", kQwen4ToolCallEndId);

    // Index all 247,587 BPE merge rules into a zero-alloc flat hash table
    merge_blob_.clear();
    merge_blob_.reserve(static_cast<std::size_t>(hdr.merge_bytes_len));
    uint32_t m_cap = 1U;
    while (m_cap < merges_count_ * 2U) {
        m_cap <<= 1U;
    }
    merge_ht_.assign(m_cap, MergeHashEntry{});
    merge_ht_mask_ = m_cap - 1U;

    for (uint32_t r = 0; r < merges_count_; ++r) {
        const std::string_view mv = pack.merge_bytes(r);
        const std::size_t sp = mv.find(' ');
        if (sp == std::string_view::npos || sp == 0 || sp + 1 >= mv.size()) {
            continue;
        }
        const uint32_t m_off = static_cast<uint32_t>(merge_blob_.size());
        merge_blob_.append(mv.data(), mv.size());

        const std::string_view left = mv.substr(0, sp);
        const std::string_view right = mv.substr(sp + 1);
        uint32_t slot = static_cast<uint32_t>(hash_merge_pair(left, right)) & merge_ht_mask_;
        while (merge_ht_[slot].rank >= 0) {
            const MergeHashEntry& cur = merge_ht_[slot];
            if (cur.left_len == left.size() && cur.right_len == right.size() &&
                std::memcmp(merge_blob_.data() + cur.merge_off, left.data(), left.size()) == 0 &&
                std::memcmp(merge_blob_.data() + cur.merge_off + cur.left_len + 1U,
                            right.data(),
                            right.size()) == 0) {
                break;
            }
            slot = (slot + 1U) & merge_ht_mask_;
        }
        if (merge_ht_[slot].rank < 0) {
            merge_ht_[slot] = MergeHashEntry{
                m_off,
                static_cast<uint16_t>(left.size()),
                static_cast<uint16_t>(right.size()),
                static_cast<int32_t>(r)};
        }
    }

    initialized_ = true;
    return true;
}

int32_t Tokenizer::lookup_gpt2_token(std::string_view gpt2_piece) const noexcept {
    if (tok_ht_.empty()) {
        return kTokenNull;
    }
    uint32_t slot = static_cast<uint32_t>(fnv1a_bytes(gpt2_piece)) & tok_ht_mask_;
    while (tok_ht_[slot].token_id != kTokenNull) {
        const TokHashEntry& e = tok_ht_[slot];
        if (e.str_len == gpt2_piece.size() &&
            std::memcmp(gpt2_tok_blob_.data() + e.str_off,
                        gpt2_piece.data(),
                        gpt2_piece.size()) == 0) {
            return e.token_id;
        }
        slot = (slot + 1U) & tok_ht_mask_;
    }
    return kTokenNull;
}

int32_t Tokenizer::lookup_merge_rank(std::string_view left_gpt2,
                                     std::string_view right_gpt2) const noexcept {
    if (merge_ht_.empty()) {
        return -1;
    }
    uint32_t slot =
        static_cast<uint32_t>(hash_merge_pair(left_gpt2, right_gpt2)) & merge_ht_mask_;
    while (merge_ht_[slot].rank >= 0) {
        const MergeHashEntry& e = merge_ht_[slot];
        if (e.left_len == left_gpt2.size() && e.right_len == right_gpt2.size() &&
            std::memcmp(merge_blob_.data() + e.merge_off,
                        left_gpt2.data(),
                        left_gpt2.size()) == 0 &&
            std::memcmp(merge_blob_.data() + e.merge_off + e.left_len + 1U,
                        right_gpt2.data(),
                        right_gpt2.size()) == 0) {
            return e.rank;
        }
        slot = (slot + 1U) & merge_ht_mask_;
    }
    return -1;
}

TokenType Tokenizer::token_type(int32_t token_id) const noexcept {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
        return TokenType::kUndefined;
    }
    return static_cast<TokenType>(token_types_[static_cast<std::size_t>(token_id)]);
}

bool Tokenizer::is_special_token(int32_t token_id) const noexcept {
    const TokenType tt = token_type(token_id);
    return tt == TokenType::kControl || tt == TokenType::kUserDefined ||
           tt == TokenType::kUnknown || tt == TokenType::kUnused;
}

bool Tokenizer::is_eog_token(int32_t token_id) const noexcept {
    return token_id == eos_token_id_ || token_id == ple_eos_token_id_ ||
           token_id == im_end_id_;
}

std::string_view Tokenizer::token_raw_piece(int32_t token_id,
                                            bool include_special) const noexcept {
    if (!initialized_ || token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
        return {};
    }
    if (!include_special) {
        const TokenType tt = token_type(token_id);
        if (tt == TokenType::kControl || tt == TokenType::kUnknown || tt == TokenType::kUnused) {
            return {};
        }
    }
    const uint32_t beg = raw_piece_offsets_[static_cast<std::size_t>(token_id)];
    const uint32_t end = raw_piece_offsets_[static_cast<std::size_t>(token_id) + 1U];
    return std::string_view(raw_piece_blob_.data() + beg, end - beg);
}

int32_t Tokenizer::special_token_to_id(std::string_view literal) const noexcept {
    for (const auto& sp : special_tokens_) {
        if (sp.text == literal) {
            return sp.token_id;
        }
    }
    return kTokenNull;
}

// ============================================================================
// 4. Qwen4 (`LLAMA_VOCAB_PRE_TYPE_QWEN35`) Pre-Tokenizer & Zero-Alloc BPE
// ============================================================================

void Tokenizer::encode_bpe_word_gpt2(std::string_view word_gpt2,
                                     std::vector<int32_t>* out) const {
    if (word_gpt2.empty()) {
        return;
    }

    // Qwen4 `ignore_merges = true` exact fast-path
    if (ignore_merges_) {
        const int32_t direct = lookup_gpt2_token(word_gpt2);
        if (direct != kTokenNull) {
            out->push_back(direct);
            return;
        }
    }

    struct Sym {
        int32_t prev;
        int32_t next;
        uint32_t off;
        uint32_t len;
    };
    struct Bigram {
        int32_t rank;
        int32_t left;
        int32_t right;
        uint32_t expected_len;

        bool operator>(const Bigram& o) const noexcept {
            return (rank > o.rank) || (rank == o.rank && left > o.left);
        }
    };

    std::vector<Sym> syms;
    syms.reserve(word_gpt2.size());
    std::size_t byte_off = 0;
    int32_t idx = 0;
    while (byte_off < word_gpt2.size()) {
        const std::size_t clen = std::min(
            word_gpt2.size() - byte_off,
            utf8_char_len_from_lead(static_cast<uint8_t>(word_gpt2[byte_off])));
        const std::size_t next_off = byte_off + clen;
        syms.push_back(Sym{
            idx - 1,
            (next_off == word_gpt2.size()) ? -1 : (idx + 1),
            static_cast<uint32_t>(byte_off),
            static_cast<uint32_t>(clen)});
        byte_off = next_off;
        ++idx;
    }

    if (syms.size() == 1U) {
        const int32_t tok = lookup_gpt2_token(word_gpt2);
        if (tok != kTokenNull) {
            out->push_back(tok);
        }
        return;
    }

    std::priority_queue<Bigram, std::vector<Bigram>, std::greater<Bigram>> pq;
    auto push_bigram = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) {
            return;
        }
        const std::string_view l_sv(word_gpt2.data() + syms[static_cast<std::size_t>(l)].off,
                                    syms[static_cast<std::size_t>(l)].len);
        const std::string_view r_sv(word_gpt2.data() + syms[static_cast<std::size_t>(r)].off,
                                    syms[static_cast<std::size_t>(r)].len);
        const int32_t rank = lookup_merge_rank(l_sv, r_sv);
        if (rank >= 0) {
            pq.push(Bigram{
                rank,
                l,
                r,
                syms[static_cast<std::size_t>(l)].len + syms[static_cast<std::size_t>(r)].len});
        }
    };

    for (int32_t i = 1; i < static_cast<int32_t>(syms.size()); ++i) {
        push_bigram(i - 1, i);
    }

    while (!pq.empty()) {
        const Bigram bg = pq.top();
        pq.pop();

        Sym& l_sym = syms[static_cast<std::size_t>(bg.left)];
        Sym& r_sym = syms[static_cast<std::size_t>(bg.right)];
        if (l_sym.len == 0U || r_sym.len == 0U ||
            (l_sym.len + r_sym.len) != bg.expected_len) {
            continue;
        }

        l_sym.len += r_sym.len;
        r_sym.len = 0U;
        l_sym.next = r_sym.next;
        if (r_sym.next >= 0) {
            syms[static_cast<std::size_t>(r_sym.next)].prev = bg.left;
        }

        push_bigram(l_sym.prev, bg.left);
        push_bigram(bg.left, l_sym.next);
    }

    for (int32_t i = 0; i >= 0; i = syms[static_cast<std::size_t>(i)].next) {
        const Sym& s = syms[static_cast<std::size_t>(i)];
        if (s.len == 0U) {
            continue;
        }
        const std::string_view piece(word_gpt2.data() + s.off, s.len);
        const int32_t tok = lookup_gpt2_token(piece);
        if (tok != kTokenNull) {
            out->push_back(tok);
        } else {
            for (std::size_t b = 0; b < piece.size(); ++b) {
                const int32_t btok = lookup_gpt2_token(piece.substr(b, 1));
                if (btok != kTokenNull) {
                    out->push_back(btok);
                }
            }
        }
    }
}

void Tokenizer::encode_raw_segment(std::string_view segment,
                                   std::vector<int32_t>* out) const {
    if (segment.empty()) {
        return;
    }

    std::vector<DecodedCpSpan> cps;
    decode_utf8_spans(segment, &cps);
    const std::size_t n_cp = cps.size();
    static constexpr uint32_t kOutOfRange = 0xFFFFFFFFU;

    auto get_cp = [&](std::size_t pos) -> uint32_t {
        return (pos < n_cp) ? cps[pos].cp : kOutOfRange;
    };
    auto get_fl = [&](std::size_t pos) -> uint8_t {
        return (pos < n_cp) ? cps[pos].flags : uint8_t{0};
    };
    auto is_lm = [](uint8_t fl) -> bool {
        return (fl & (kCatLetter | kCatMark)) != 0U;
    };
    auto is_punct_or_sym = [](uint8_t fl) -> bool {
        return (fl & kCatValid) != 0U &&
               (fl & (kCatWhitespace | kCatLetter | kCatMark | kCatNumber)) == 0U;
    };

    std::string word_gpt2;
    word_gpt2.reserve(128);
    auto emit_cp_range = [&](std::size_t cp_beg, std::size_t cp_end) {
        if (cp_beg >= cp_end) {
            return;
        }
        const uint32_t b_beg = cps[cp_beg].byte_beg;
        const uint32_t b_end = cps[cp_end - 1U].byte_end;
        word_gpt2.clear();
        for (uint32_t b = b_beg; b < b_end; ++b) {
            const auto& g = byte_to_gpt2_[static_cast<uint8_t>(segment[b])];
            word_gpt2.append(g.data(), g.size());
        }
        encode_bpe_word_gpt2(word_gpt2, out);
    };

    std::size_t pos = 0;
    while (pos < n_cp) {
        const std::size_t ini = pos;
        const uint32_t cpt = get_cp(pos);
        const uint8_t fl = get_fl(pos);

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1U < n_cp) {
            const uint32_t c1 = ascii_tolower_cp(get_cp(pos + 1U));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                emit_cp_range(ini, pos + 2U);
                pos += 2U;
                continue;
            }
            if (pos + 2U < n_cp) {
                const uint32_t c2 = ascii_tolower_cp(get_cp(pos + 2U));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    emit_cp_range(ini, pos + 3U);
                    pos += 3U;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || (fl & kCatNumber) != 0U)) {
            if (is_lm(fl) || is_lm(get_fl(pos + 1U))) {
                ++pos;
                while (is_lm(get_fl(pos))) {
                    ++pos;
                }
                emit_cp_range(ini, pos);
                continue;
            }
        }

        // 3. \p{N} (single digit)
        if ((fl & kCatNumber) != 0U) {
            ++pos;
            emit_cp_range(ini, pos);
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        const uint8_t fl2 = (cpt == ' ') ? get_fl(pos + 1U) : fl;
        if (is_punct_or_sym(fl2)) {
            pos += (cpt == ' ') ? 1U : 0U;
            while (is_punct_or_sym(get_fl(pos))) {
                ++pos;
            }
            while (get_cp(pos) == '\r' || get_cp(pos) == '\n') {
                ++pos;
            }
            emit_cp_range(ini, pos);
            continue;
        }

        // 5. \s*[\r\n]+  |  \s+(?!\S)  |  \s+
        std::size_t num_ws = 0;
        std::size_t last_end_rn = 0;
        while ((get_fl(pos + num_ws) & kCatWhitespace) != 0U) {
            const uint32_t c2 = get_cp(pos + num_ws);
            if (c2 == '\r' || c2 == '\n') {
                last_end_rn = pos + num_ws + 1U;
            }
            ++num_ws;
        }

        if (last_end_rn > 0U) {
            pos = last_end_rn;
            emit_cp_range(ini, pos);
            continue;
        }
        if (num_ws > 1U && get_cp(pos + num_ws) != kOutOfRange) {
            pos += num_ws - 1U;
            emit_cp_range(ini, pos);
            continue;
        }
        if (num_ws > 0U) {
            pos += num_ws;
            emit_cp_range(ini, pos);
            continue;
        }

        ++pos;
        emit_cp_range(ini, pos);
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text,
                                       bool add_special,
                                       bool parse_special) const {
    std::vector<int32_t> out;
    if (!initialized_) {
        return out;
    }
    out.reserve(text.size() / 3U + 8U);

    if (add_special && add_bos_) {
        out.push_back(ple_eos_token_id_);
    }

    if (!parse_special || special_tokens_.empty()) {
        encode_raw_segment(text, &out);
    } else {
        // Partition `text` matching llama.cpp `tokenizer_st_partition`: iterate special tokens
        // in descending-length / vocabulary-priority order, splitting untouched raw fragments.
        struct Frag {
            bool is_special;
            int32_t token_id;
            std::size_t off;
            std::size_t len;
        };
        std::vector<Frag> frags;
        if (!text.empty()) {
            frags.push_back(Frag{false, kTokenNull, 0U, text.size()});
        }
        for (const auto& sp : special_tokens_) {
            if (sp.text.size() > text.size()) {
                continue;
            }
            for (std::size_t fi = 0; fi < frags.size(); ++fi) {
                if (frags[fi].is_special || frags[fi].len < sp.text.size()) {
                    continue;
                }
                const std::string_view sub(text.data() + frags[fi].off, frags[fi].len);
                const std::size_t hit = sub.find(sp.text);
                if (hit == std::string_view::npos) {
                    continue;
                }
                const std::size_t orig_off = frags[fi].off;
                const std::size_t orig_len = frags[fi].len;
                std::vector<Frag> repl;
                repl.reserve(3);
                if (hit > 0U) {
                    repl.push_back(Frag{false, kTokenNull, orig_off, hit});
                }
                repl.push_back(
                    Frag{true, sp.token_id, orig_off + hit, sp.text.size()});
                const std::size_t tail_off = hit + sp.text.size();
                if (tail_off < orig_len) {
                    repl.push_back(
                        Frag{false, kTokenNull, orig_off + tail_off, orig_len - tail_off});
                }
                frags.erase(frags.begin() + static_cast<std::ptrdiff_t>(fi));
                frags.insert(frags.begin() + static_cast<std::ptrdiff_t>(fi),
                             repl.begin(),
                             repl.end());
                if (hit > 0U) {
                    ++fi;  // Advance onto the inserted special-token fragment
                }
            }
        }
        for (const auto& f : frags) {
            if (f.is_special) {
                out.push_back(f.token_id);
            } else {
                encode_raw_segment(text.substr(f.off, f.len), &out);
            }
        }
    }

    if (add_special && add_eos_) {
        out.push_back(eos_token_id_);
    }
    return out;
}

std::string Tokenizer::decode(std::span<const int32_t> tokens,
                              bool skip_special_tokens) const {
    if (!initialized_) {
        return {};
    }
    std::string out;
    out.reserve(tokens.size() * 4U);
    for (int32_t tid : tokens) {
        const std::string_view piece = token_raw_piece(tid, /*include_special=*/!skip_special_tokens);
        out.append(piece.data(), piece.size());
    }
    return out;
}

// ============================================================================
// 5. Exact Qwen4 ChatML Formatter (`apply_chat_template` & `encode_chat`)
// ============================================================================

namespace {

bool resolve_qwen4_effort(const ChatTemplateOptions& opts,
                          std::string* effort_out,
                          std::string* err_out) {
    if (!opts.reasoning_effort.empty() && opts.reasoning_effort != "xhigh" &&
        opts.reasoning_effort != "high" && opts.reasoning_effort != "low" &&
        opts.reasoning_effort != "off") {
        return set_err(err_out,
                       "Unsupported reasoning_effort: " + opts.reasoning_effort +
                           " (expected xhigh, high, low, or off)");
    }
    if (!opts.enable_thinking.has_value()) {
        *effort_out = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
        return true;
    }
    if (*opts.enable_thinking) {
        if (opts.reasoning_effort == "off") {
            return set_err(
                err_out,
                "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off");
        }
        *effort_out = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
        return true;
    }
    if (!opts.reasoning_effort.empty() && opts.reasoning_effort != "off") {
        return set_err(
            err_out,
            "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" +
                opts.reasoning_effort);
    }
    *effort_out = "off";
    return true;
}

std::vector<const ChatMessage*> reorder_qwen4_tool_messages(
    std::span<const ChatMessage> messages) {
    std::vector<const ChatMessage*> ordered;
    ordered.reserve(messages.size());
    std::vector<std::string> call_ids;
    struct PendingTool {
        int pos;
        const ChatMessage* msg;
    };
    std::vector<PendingTool> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const PendingTool& a, const PendingTool& b) {
                                 return a.pos < b.pos;
                             });
        }
        for (const auto& item : pending) {
            ordered.push_back(item.msg);
        }
        pending.clear();
        unresolved = false;
    };

    for (const auto& m : messages) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) {
                        call_ids.push_back(tc.id);
                    }
                }
            }
            ordered.push_back(&m);
        } else {
            int match_pos = -1;
            if (!m.tool_call_id.empty()) {
                for (std::size_t i = 0; i < call_ids.size(); ++i) {
                    if (call_ids[i] == m.tool_call_id) {
                        match_pos = static_cast<int>(i);
                        break;
                    }
                }
            }
            if (match_pos < 0) {
                unresolved = true;
            }
            pending.push_back(PendingTool{match_pos, &m});
        }
    }
    flush_pending();
    return ordered;
}

std::string build_tools_preamble(const std::vector<std::string>& tools_json) {
    std::string s =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto& tj : tools_json) {
        s.append(tj);
        s.push_back('\n');
    }
    s.append("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
             "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
             "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    return s;
}

}  // namespace

bool Tokenizer::apply_chat_template(std::span<const ChatMessage> messages,
                                    std::string* out_formatted,
                                    const ChatTemplateOptions& opts,
                                    std::string* err_out) const {
    if (out_formatted == nullptr) {
        return set_err(err_out, "Null out_formatted");
    }
    std::string effort;
    if (!resolve_qwen4_effort(opts, &effort, err_out)) {
        return false;
    }

    const auto ordered = reorder_qwen4_tool_messages(messages);
    int last_user_idx = -1;
    if (!opts.preserve_thinking) {
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i]->role == "user") {
                last_user_idx = static_cast<int>(i);
            }
        }
    }

    std::string out;
    out.reserve(512);
    out.append("<|im_start|>system\nReasoning effort is set to ");
    out.append(effort);
    out.push_back('.');
    if (!opts.tools_json.empty()) {
        out.append("\n\n");
        out.append(build_tools_preamble(opts.tools_json));
    }
    out.append("<|im_end|>\n");

    for (std::size_t i = 0; i < ordered.size(); ++i) {
        const ChatMessage& m = *ordered[i];
        const std::string_view role = (m.role == "developer") ? "system" : std::string_view(m.role);
        if (role == "system" || role == "user") {
            out.append("<|im_start|>");
            out.append(role);
            out.push_back('\n');
            out.append(m.content);
            out.append("<|im_end|>\n");
        } else if (role == "assistant") {
            std::string_view reasoning;
            if (opts.preserve_thinking || static_cast<int>(i) >= last_user_idx) {
                reasoning = trim_ascii_ws(m.reasoning_content);
            }
            const std::string_view content = trim_ascii_ws(m.content);
            out.append("<|im_start|>assistant\n<think>");
            out.append(reasoning);
            out.append("</think>");
            out.append(content);
            for (const auto& tc : m.tool_calls) {
                out.append("<tool_call>\n<function=");
                out.append(tc.name);
                out.append(">\n");
                for (const auto& arg : tc.arguments) {
                    out.append("<parameter=");
                    out.append(arg.name);
                    out.append(">\n");
                    out.append(arg.value);
                    out.append("\n</parameter>\n");
                }
                out.append("</function>\n</tool_call>");
            }
            out.append("<|im_end|>\n");
        } else if (role == "tool") {
            out.append("<|im_start|>tool\n");
            out.append(m.content);
            out.append("\n<|im_end|>\n");
        } else {
            return set_err(err_out, "Unsupported chat message role: " + m.role);
        }
    }

    if (opts.add_generation_prompt) {
        out.append("<|im_start|>assistant\n<think>");
        if (effort == "off") {
            out.append("</think>");
        }
    }

    *out_formatted = std::move(out);
    return true;
}

bool Tokenizer::encode_chat(std::span<const ChatMessage> messages,
                            std::vector<int32_t>* out_tokens,
                            const ChatTemplateOptions& opts,
                            std::string* err_out) const {
    if (!initialized_ || out_tokens == nullptr) {
        return set_err(err_out, "Tokenizer uninitialized or null out_tokens");
    }
    std::string effort;
    if (!resolve_qwen4_effort(opts, &effort, err_out)) {
        return false;
    }

    const auto ordered = reorder_qwen4_tool_messages(messages);
    int last_user_idx = -1;
    if (!opts.preserve_thinking) {
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i]->role == "user") {
                last_user_idx = static_cast<int>(i);
            }
        }
    }

    out_tokens->clear();
    auto push_raw = [&](std::string_view sv) { encode_raw_segment(sv, out_tokens); };

    out_tokens->push_back(im_start_id_);
    std::string sys_pre = "system\nReasoning effort is set to " + effort + ".";
    if (!opts.tools_json.empty()) {
        sys_pre.append("\n\n");
        sys_pre.append(build_tools_preamble(opts.tools_json));
    }
    push_raw(sys_pre);
    out_tokens->push_back(im_end_id_);
    push_raw("\n");

    for (std::size_t i = 0; i < ordered.size(); ++i) {
        const ChatMessage& m = *ordered[i];
        const std::string_view role = (m.role == "developer") ? "system" : std::string_view(m.role);
        if (role == "system" || role == "user") {
            out_tokens->push_back(im_start_id_);
            std::string body(role);
            body.push_back('\n');
            body.append(m.content);
            push_raw(body);
            out_tokens->push_back(im_end_id_);
            push_raw("\n");
        } else if (role == "assistant") {
            std::string_view reasoning;
            if (opts.preserve_thinking || static_cast<int>(i) >= last_user_idx) {
                reasoning = trim_ascii_ws(m.reasoning_content);
            }
            const std::string_view content = trim_ascii_ws(m.content);
            out_tokens->push_back(im_start_id_);
            push_raw("assistant\n");
            out_tokens->push_back(think_start_id_);
            if (!reasoning.empty()) {
                push_raw(reasoning);
            }
            out_tokens->push_back(think_end_id_);
            if (!content.empty()) {
                push_raw(content);
            }
            for (const auto& tc : m.tool_calls) {
                out_tokens->push_back(tool_call_start_id_);
                std::string tc_body = "\n<function=" + tc.name + ">\n";
                for (const auto& arg : tc.arguments) {
                    tc_body.append("<parameter=");
                    tc_body.append(arg.name);
                    tc_body.append(">\n");
                    tc_body.append(arg.value);
                    tc_body.append("\n</parameter>\n");
                }
                tc_body.append("</function>\n");
                push_raw(tc_body);
                out_tokens->push_back(tool_call_end_id_);
            }
            out_tokens->push_back(im_end_id_);
            push_raw("\n");
        } else if (role == "tool") {
            out_tokens->push_back(im_start_id_);
            std::string body = "tool\n" + m.content + "\n";
            push_raw(body);
            out_tokens->push_back(im_end_id_);
            push_raw("\n");
        } else {
            return set_err(err_out, "Unsupported chat message role: " + m.role);
        }
    }

    if (opts.add_generation_prompt) {
        out_tokens->push_back(im_start_id_);
        push_raw("assistant\n");
        out_tokens->push_back(think_start_id_);
        if (effort == "off") {
            out_tokens->push_back(think_end_id_);
        }
    }
    return true;
}

bool Tokenizer::encode_chat_multimodal(std::span<const ChatMessage> messages,
                                       std::vector<std::vector<int32_t>>* out_text_chunks,
                                       std::vector<uint32_t>* out_image_indices,
                                       const ChatTemplateOptions& opts,
                                       std::string* err_out) const {
    if (!initialized_ || out_text_chunks == nullptr || out_image_indices == nullptr) {
        return set_err(err_out, "Tokenizer uninitialized or null multimodal output");
    }
    std::string effort;
    if (!resolve_qwen4_effort(opts, &effort, err_out)) {
        return false;
    }

    const auto ordered = reorder_qwen4_tool_messages(messages);
    int last_user_idx = -1;
    if (!opts.preserve_thinking) {
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            if (ordered[i]->role == "user") {
                last_user_idx = static_cast<int>(i);
            }
        }
    }

    out_text_chunks->clear();
    out_image_indices->clear();
    out_text_chunks->emplace_back();

    auto cur_vec = [&]() -> std::vector<int32_t>* { return &out_text_chunks->back(); };
    auto push_tok = [&](int32_t tid) { cur_vec()->push_back(tid); };
    auto push_raw = [&](std::string_view sv) {
        if (!sv.empty()) {
            encode_raw_segment(sv, cur_vec());
        }
    };

    push_tok(im_start_id_);
    std::string sys_pre = "system\nReasoning effort is set to " + effort + ".";
    if (!opts.tools_json.empty()) {
        sys_pre.append("\n\n");
        sys_pre.append(build_tools_preamble(opts.tools_json));
    }
    push_raw(sys_pre);
    push_tok(im_end_id_);
    push_raw("\n");

    for (std::size_t i = 0; i < ordered.size(); ++i) {
        const ChatMessage& m = *ordered[i];
        const std::string_view role = (m.role == "developer") ? "system" : std::string_view(m.role);
        if (role == "system" || role == "user") {
            push_tok(im_start_id_);
            std::string pending(role);
            pending.push_back('\n');
            if (!m.content_parts.empty()) {
                for (const auto& part : m.content_parts) {
                    if (part.is_image) {
                        push_raw(pending);
                        pending.clear();
                        out_image_indices->push_back(part.image_index);
                        out_text_chunks->emplace_back();
                    } else {
                        pending.append(part.text);
                    }
                }
                push_raw(pending);
            } else {
                pending.append(m.content);
                push_raw(pending);
            }
            push_tok(im_end_id_);
            push_raw("\n");
        } else if (role == "assistant") {
            std::string_view reasoning;
            if (opts.preserve_thinking || static_cast<int>(i) >= last_user_idx) {
                reasoning = trim_ascii_ws(m.reasoning_content);
            }
            const std::string_view content = trim_ascii_ws(m.content);
            push_tok(im_start_id_);
            push_raw("assistant\n");
            push_tok(think_start_id_);
            if (!reasoning.empty()) {
                push_raw(reasoning);
            }
            push_tok(think_end_id_);
            if (!content.empty()) {
                push_raw(content);
            }
            for (const auto& tc : m.tool_calls) {
                push_tok(tool_call_start_id_);
                std::string tc_body = "\n<function=" + tc.name + ">\n";
                for (const auto& arg : tc.arguments) {
                    tc_body.append("<parameter=");
                    tc_body.append(arg.name);
                    tc_body.append(">\n");
                    tc_body.append(arg.value);
                    tc_body.append("\n</parameter>\n");
                }
                tc_body.append("</function>\n");
                push_raw(tc_body);
                push_tok(tool_call_end_id_);
            }
            push_tok(im_end_id_);
            push_raw("\n");
        } else if (role == "tool") {
            push_tok(im_start_id_);
            std::string body = "tool\n" + m.content + "\n";
            push_raw(body);
            push_tok(im_end_id_);
            push_raw("\n");
        } else {
            return set_err(err_out, "Unsupported chat message role: " + m.role);
        }
    }

    if (opts.add_generation_prompt) {
        push_tok(im_start_id_);
        push_raw("assistant\n");
        push_tok(think_start_id_);
        if (effort == "off") {
            push_tok(think_end_id_);
        }
    }
    return true;
}

}  // namespace xcal
