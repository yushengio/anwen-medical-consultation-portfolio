"""不含患者资料的两页PDF，直接用已有pypdf生成。"""
import io

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def synthetic_pdf(pages: list[list[str]]) -> bytes:
    writer=PdfWriter()
    for lines in pages:
        page=writer.add_blank_page(width=595,height=842)
        font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),
                               NameObject("/BaseFont"):NameObject("/Helvetica")})
        page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):font})})
        stream=DecodedStreamObject()
        stream.set_data(("BT /F1 12 Tf 40 750 Td "+" 0 -20 Td ".join(
            "("+line.replace("\\","\\\\").replace("(","\\(").replace(")","\\)")+") Tj" for line in lines)+" ET").encode("ascii"))
        page[NameObject("/Contents")]=writer._add_object(stream)
    output=io.BytesIO()
    writer.write(output)
    return output.getvalue()
